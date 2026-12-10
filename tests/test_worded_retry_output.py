"""An unreadable ``WordedRetryOutput`` is retried with its own wording, and never merged."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from pydantic_ai import ModelRetry
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from akgentic.llm import (
    OUTPUT_TOOL_NAME,
    ModelConfig,
    ReactAgent,
    ReactAgentConfig,
    RuntimeConfig,
    WordedRetryCapability,
    WordedRetryOutput,
)


class _Notes(WordedRetryOutput):
    notes: list[str]


class _Told(_Notes):
    @classmethod
    def unreadable_output_error(cls, error: ValidationError) -> str:
        return "Nothing was kept."


def _parse_error(raw: str = '{"notes": []}Done.') -> ValidationError:
    with pytest.raises(ValidationError) as raised:
        _Notes.model_validate_json(raw)
    return raised.value


def _on_error(output_type: object, error: ValidationError | ModelRetry) -> None:
    asyncio.run(
        WordedRetryCapability().on_output_validate_error(
            SimpleNamespace(partial_output=False),  # type: ignore[arg-type]
            output_context=MagicMock(output_type=output_type),
            output="",
            error=error,
        )
    )


class TestTheOutputToolName:
    def test_the_name_is_the_one_persisted_histories_carry(self) -> None:
        """Every recorded answer, and every route that served a non-strict tool, used it."""
        assert OUTPUT_TOOL_NAME == "final_result"


class TestAnUnreadableOutput:
    def test_the_default_retry_says_none_of_it_was_used_and_names_the_error(self) -> None:
        with pytest.raises(ModelRetry) as raised:
            _on_error(_Notes, _parse_error())

        lines = raised.value.message.splitlines()
        assert lines[0] == "Your reply could not be read, so none of it was used."
        assert lines[1].startswith("- Invalid JSON: trailing characters")
        assert lines[2] == f"Send your whole reply again as one call to {OUTPUT_TOOL_NAME}."
        assert len(lines) == 3
        assert "JSON object" not in raised.value.message
        assert "ONE" not in raised.value.message

    def test_a_field_error_is_located_without_the_input(self) -> None:
        text = _Notes.unreadable_output_error(_parse_error('{"notes": "rejected-input"}'))

        assert "- notes: Input should be a valid array" in text
        assert "rejected-input" not in text  # the raw output is already in context

    def test_the_schema_words_its_own_retry(self) -> None:
        with pytest.raises(ModelRetry) as raised:
            _on_error(_Told, _parse_error())

        assert raised.value.message == "Nothing was kept."

    def test_another_output_type_keeps_pydantic_ais_retry(self) -> None:
        error = _parse_error()

        with pytest.raises(ValidationError) as raised:
            _on_error(str, error)

        assert raised.value is error

    def test_a_model_retry_passes_through_unchanged(self) -> None:
        retry = ModelRetry("already rewritten")

        with pytest.raises(ModelRetry) as raised:
            _on_error(_Notes, retry)

        assert raised.value is retry


def _openai_run(
    monkeypatch: pytest.MonkeyPatch, first: list[TextPart | ToolCallPart]
) -> tuple[_Notes, list[str]]:
    """One ``ReactAgent`` run on OpenAI: ``first`` as the reply, then a fix via the output tool.

    The output is a strict output tool (ADR-027), so the fix is a tool call; ``first`` holds
    whatever the reply under test is made of.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = ReactAgentConfig(
        model_cfg=ModelConfig(provider="openai", model="gpt-4o"),
        runtime_cfg=RuntimeConfig(retries=3),
    )
    react_agent = ReactAgent(config=config)
    retry_prompts: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        retry_prompts.extend(
            part.model_response()
            for message in messages
            for part in message.parts
            if isinstance(part, RetryPromptPart)
        )
        if retry_prompts:
            fixed = ToolCallPart(tool_name=info.output_tools[0].name, args={"notes": ["fixed"]})
            return ModelResponse(parts=[fixed])
        return ModelResponse(parts=list(first))

    try:
        with react_agent.pydantic_agent.override(model=FunctionModel(model)):
            output = react_agent.run_sync("go", output_type=_Notes)
    finally:
        react_agent.close()
    return output, retry_prompts


class TestInARealRun:
    def test_a_reply_written_as_text_is_never_the_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two valid objects as text are refused, not merged: only the output tool answers."""
        output, retry_prompts = _openai_run(
            monkeypatch, [TextPart('{"notes": ["a"]}'), TextPart('{"notes": ["b"]}')]
        )

        assert len(retry_prompts) == 1
        assert "tool call" in retry_prompts[0]
        assert output == _Notes(notes=["fixed"])

    def test_an_unreadable_output_tool_call_gets_the_schemas_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output, retry_prompts = _openai_run(
            monkeypatch, [ToolCallPart(tool_name=OUTPUT_TOOL_NAME, args={"notes": "a"})]
        )

        assert len(retry_prompts) == 1
        assert "Your reply could not be read, so none of it was used." in retry_prompts[0]
        assert output == _Notes(notes=["fixed"])

    def test_two_objects_in_one_output_tool_call_are_never_merged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Arguments delivered as a string, the shape OpenAI-compatible adapters send.

        ``{...}{...}`` does not parse, so the call is retried as unreadable; folding the
        two objects into one answer would act on a reply the model never sent.
        """
        args = '{"notes": ["a"]}{"notes": ["b"]}'
        output, retry_prompts = _openai_run(
            monkeypatch, [ToolCallPart(tool_name=OUTPUT_TOOL_NAME, args=args)]
        )

        assert len(retry_prompts) == 1
        assert "Your reply could not be read, so none of it was used." in retry_prompts[0]
        assert output == _Notes(notes=["fixed"])
