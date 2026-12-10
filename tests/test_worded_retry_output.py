"""An unreadable ``WordedRetryOutput`` is retried with its own wording, and never merged."""

import asyncio
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from pydantic_ai import ModelRetry
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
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


# Since pydantic-ai 2.60 a retry never reaches a model as a `RetryPromptPart`. A retried output
# tool call answers its own call as a `ToolReturnPart` with `outcome='retried'`; feedback bound to
# no call goes out as a user prompt fenced in one of these tags, `<system>` for a reply that called
# no output tool.
_RETRY_FENCES = ("<retry_feedback>", "<validation_errors>", "<system>")


class _OpenAIRun(NamedTuple):
    output: _Notes
    retry_prompts: list[str]
    stored: list[ModelMessage]


def _retry_prompts_of(message: ModelMessage) -> list[str]:
    prompts: list[str] = []
    for part in message.parts:
        if isinstance(part, ToolReturnPart) and part.outcome == "retried":
            prompts.append(part.model_response_str())
        elif (
            isinstance(part, UserPromptPart)
            and isinstance(part.content, str)
            and any(fence in part.content for fence in _RETRY_FENCES)
        ):
            prompts.append(part.content)
    return prompts


def _openai_run(
    monkeypatch: pytest.MonkeyPatch,
    first: list[TextPart | ToolCallPart],
    history: list[ModelMessage] | None = None,
) -> _OpenAIRun:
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
    if history is not None:
        react_agent.context.restore(history)
    retry_prompts: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Only this request: a restored history's own retry is sent the same way.
        retry_prompts.extend(_retry_prompts_of(messages[-1]))
        if retry_prompts:
            fixed = ToolCallPart(tool_name=info.output_tools[0].name, args={"notes": ["fixed"]})
            return ModelResponse(parts=[fixed])
        return ModelResponse(parts=list(first))

    try:
        with react_agent.pydantic_agent.override(model=FunctionModel(model)):
            output = react_agent.run_sync("go", output_type=_Notes)
        stored = react_agent.context.messages
    finally:
        react_agent.close()
    return _OpenAIRun(output, retry_prompts, stored)


def _parts_of(messages: list[ModelMessage], part_type: type[object]) -> list[object]:
    return [part for message in messages for part in message.parts if isinstance(part, part_type)]


class TestInARealRun:
    def test_a_reply_written_as_text_is_never_the_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two valid objects as text are refused, not merged: only the output tool answers."""
        run = _openai_run(monkeypatch, [TextPart('{"notes": ["a"]}'), TextPart('{"notes": ["b"]}')])

        assert len(run.retry_prompts) == 1
        assert "tool call" in run.retry_prompts[0]
        assert run.output == _Notes(notes=["fixed"])
        assert len(_parts_of(run.stored, RetryFeedbackPart)) == 1

    def test_an_unreadable_output_tool_call_gets_the_schemas_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = _openai_run(
            monkeypatch, [ToolCallPart(tool_name=OUTPUT_TOOL_NAME, args={"notes": "a"})]
        )

        assert run.output == _Notes(notes=["fixed"])
        assert len(run.retry_prompts) == 1
        assert "Your reply could not be read, so none of it was used." in run.retry_prompts[0]
        retried = [
            part
            for part in _parts_of(run.stored, ToolReturnPart)
            if isinstance(part, ToolReturnPart) and part.outcome == "retried"
        ]
        assert len(retried) == 1
        assert "Your reply could not be read, so none of it was used." in (
            retried[0].model_response_str()
        )

    def test_two_objects_in_one_output_tool_call_are_never_merged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Arguments delivered as a string, the shape OpenAI-compatible adapters send.

        ``{...}{...}`` does not parse, so the call is retried as unreadable; folding the
        two objects into one answer would act on a reply the model never sent.
        """
        args = '{"notes": ["a"]}{"notes": ["b"]}'
        run = _openai_run(monkeypatch, [ToolCallPart(tool_name=OUTPUT_TOOL_NAME, args=args)])

        assert len(run.retry_prompts) == 1
        assert "Your reply could not be read, so none of it was used." in run.retry_prompts[0]
        assert run.output == _Notes(notes=["fixed"])

    def test_a_history_holding_a_legacy_retry_prompt_still_runs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A history persisted before pydantic-ai 2.60 can hold the deprecated part.
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content="earlier")]),
            ModelResponse(parts=[TextPart(content="Done.")]),
            ModelRequest(parts=[RetryPromptPart(content="Reply with the schema.")]),
            ModelResponse(parts=[TextPart(content='{"notes": ["earlier"]}')]),
        ]

        run = _openai_run(
            monkeypatch,
            [ToolCallPart(tool_name=OUTPUT_TOOL_NAME, args={"notes": ["a"]})],
            history=history,
        )

        assert run.output == _Notes(notes=["a"])
        assert run.retry_prompts == []
        assert len(_parts_of(run.stored, RetryPromptPart)) == 1
