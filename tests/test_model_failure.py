"""The text of a run no model answered, for the shapes a run does not easily produce.

The ordinary shapes are asserted through real runs, in ``test_provider_retry_layers.py`` and
``test_agent.py``.
"""

from datetime import UTC, datetime, timedelta
from typing import Literal

import pytest
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelAPIError, ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelRequestAttempt, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel

from akgentic.llm.model_failure import describe_model_failure

_NO_MESSAGE = "no readable message from the provider"


class _NamedModel(FunctionModel):
    """A model that is never called, with a chosen name and provider."""

    def __init__(self, model_name: str, provider: str) -> None:
        super().__init__(self._never_called, model_name=model_name)
        self._provider_name = provider

    @staticmethod
    def _never_called(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise AssertionError("the formatter must not call the model")

    @property
    def system(self) -> str:
        return self._provider_name


_GPT = _NamedModel("gpt-4o", "openai")
_CLAUDE = _NamedModel("claude-opus-5-5", "anthropic")


def _attempt(
    model: Model, error: str | None, outcome: Literal["error", "rejected"] = "error"
) -> ModelRequestAttempt:
    return ModelRequestAttempt(
        model_name=model.model_name,
        provider_name=model.system,
        outcome=outcome,
        error=error,
        timestamp=datetime.now(UTC),
        duration=timedelta(seconds=1),
    )


def _group(
    exceptions: list[Exception], attempts: list[ModelRequestAttempt]
) -> FallbackExceptionGroup:
    group = FallbackExceptionGroup("All models from FallbackModel failed", exceptions)
    group.attempts = attempts
    return group


@pytest.mark.parametrize(
    ("body", "cause"),
    [
        ({"message": "Overloaded"}, "Overloaded"),
        ({"error": {"message": "Overloaded"}}, "Overloaded"),
        ('{"object": "error", "message": "Service tier exceeded"}', "Service tier exceeded"),
        ("Provider returned error", "Provider returned error"),
        ({"message": "first line\n  second line"}, "first line second line"),
        ("<html>Bad Gateway</html>", _NO_MESSAGE),
        ({"message": "<html>Bad Gateway</html>"}, _NO_MESSAGE),
        ('{"error": {"message": "cut o', _NO_MESSAGE),
        ('[{"error": {"message": "cut o', _NO_MESSAGE),
        ("[E42] Model unavailable", "[E42] Model unavailable"),
        ('{"detail": "secret"}', _NO_MESSAGE),
        ({"detail": "secret"}, _NO_MESSAGE),
        ({"message": {"text": "secret"}}, _NO_MESSAGE),
        ({"error": {"message": 42}}, _NO_MESSAGE),
        ({"message": "  \n"}, _NO_MESSAGE),
        ("", _NO_MESSAGE),
        ("\ud800", "\ud800"),
        (["secret"], _NO_MESSAGE),
        (b"secret", _NO_MESSAGE),
        (None, _NO_MESSAGE),
    ],
    ids=[
        "inner-object",
        "envelope",
        "mistral-json-string",
        "plain-string",
        "multi-line-message",
        "html",
        "html-wrapped-as-a-message",
        "truncated-json",
        "truncated-json-list",
        "plain-string-starting-with-a-bracket",
        "json-string-without-a-message",
        "object-without-a-message",
        "non-string-message",
        "non-string-enveloped-message",
        "blank-message",
        "empty-string",
        "unencodable-string",
        "list",
        "bytes",
        "none",
    ],
)
def test_an_http_error_gives_its_status_and_the_providers_message(body: object, cause: str) -> None:
    """The message is read whatever the body's shape, and an unreadable body is never quoted."""
    error = ModelHTTPError(status_code=502, model_name="gpt-4o", body=body)

    text = describe_model_failure(error, _GPT)

    assert text == f"No model answered:\n- gpt-4o (openai): 502, {cause}"


def test_an_error_without_a_text_still_gets_its_line() -> None:
    """Neither an empty cause nor the exception's class name."""
    text = describe_model_failure(ModelAPIError("gpt-4o", ""), _GPT)

    assert text == f"No model answered:\n- gpt-4o (openai): {_NO_MESSAGE}"


def test_a_rejected_attempt_gets_its_own_line_in_order() -> None:
    """The rejection is collapsed at the end of ``exceptions``, so the lines follow ``attempts``."""
    group = _group(
        [ModelAPIError("claude-opus-5-5", "Connection error."), ValueError("1 rejected")],
        [
            _attempt(_GPT, None, "rejected"),
            _attempt(_CLAUDE, "ModelConnectionError: Connection error."),
        ],
    )

    assert describe_model_failure(group, FallbackModel(_GPT, _CLAUDE)) == (
        "No model answered:\n"
        "- gpt-4o (openai): response rejected\n"
        "- claude-opus-5-5 (anthropic): Connection error."
    )


def test_more_attempts_than_exceptions_gives_neither_a_class_name_nor_a_body() -> None:
    """The cause then comes from the attempt's own text, stripped of what a user cannot read."""
    http_error = ModelHTTPError(status_code=429, model_name="gpt-4o", body={"message": "secret"})
    group = _group(
        [ModelAPIError("claude-opus-5-5", "Request timed out.")],
        [
            _attempt(_GPT, f"ModelRateLimitError: {http_error}"),
            _attempt(_GPT, "ModelAPIError"),
            _attempt(_CLAUDE, "ModelTimeoutError: Request timed out."),
        ],
    )

    assert describe_model_failure(group, FallbackModel(_GPT, _CLAUDE)) == (
        "No model answered:\n"
        "- gpt-4o (openai): 429\n"
        f"- gpt-4o (openai): {_NO_MESSAGE}\n"
        "- claude-opus-5-5 (anthropic): Request timed out."
    )


def test_a_bare_error_from_a_chain_names_the_provider_of_the_model_that_broke() -> None:
    """A stream that breaks after its first event does not advance the chain."""
    error = ModelAPIError("claude-opus-5-5", "Connection error.")

    assert describe_model_failure(error, FallbackModel(_GPT, _CLAUDE)) == (
        "No model answered:\n- claude-opus-5-5 (anthropic): Connection error."
    )


@pytest.mark.parametrize(
    "model",
    [_CLAUDE, FallbackModel(_GPT, _NamedModel("gpt-4o", "azure"))],
    ids=["name-unknown-to-the-run", "name-shared-by-two-providers"],
)
def test_an_uncertain_provider_is_left_out(model: Model) -> None:
    """No provider is better than a wrong one."""
    error = ModelAPIError("gpt-4o", "Connection error.")

    assert describe_model_failure(error, model) == (
        "No model answered:\n- gpt-4o: Connection error."
    )
