"""The error of a run no model answered, and its text (ADR-024 Decision 4)."""

import re

from pydantic import BaseModel, TypeAdapter
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelAPIError, ModelHTTPError
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_core import from_json

_NO_MESSAGE = "no readable message from the provider"

# The start of str(ModelHTTPError), which goes on with the raw body.
_HTTP_ERROR_TEXT = re.compile(r"status_code: (\d+), model_name: ")


class NoModelAnsweredError(RuntimeError):
    """No model answered the run, whether it had one model or a fallback chain.

    ``str(error)`` lists each model tried, in order, with the cause of its failure. The original
    error is ``__cause__``: a ``ModelAPIError``, or a ``FallbackExceptionGroup`` whose
    ``exceptions`` are the provider errors.
    """


class _ErrorDetail(BaseModel):
    """The object holding the provider's message."""

    message: str


class _ErrorEnvelope(BaseModel):
    """A full error body, ``{"error": {"message": ...}}``."""

    error: _ErrorDetail


# Separate from `providers._ProviderErrorBody`, which decides whether a 429 is retried:
# requiring a message there would change the retry policy.
_ERROR_BODY: TypeAdapter[_ErrorEnvelope | _ErrorDetail] = TypeAdapter(_ErrorEnvelope | _ErrorDetail)


def describe_model_failure(error: ModelAPIError | FallbackExceptionGroup, model: Model) -> str:
    """Return the text of a run no model answered: a title, then one line per model tried.

    Args:
        error: What the run raised.
        model: The model that run was given, a ``FallbackModel`` for a chain.
    """
    if isinstance(error, FallbackExceptionGroup):
        lines = _chain_lines(error)
    else:
        lines = [_line(error.model_name, _provider_of(error.model_name, model), _cause(error))]
    return "\n".join(["No model answered:", *lines])


def _chain_lines(group: FallbackExceptionGroup) -> list[str]:
    """One line per attempt, in order.

    Only ``exceptions`` holds the status and the body, and it matches ``attempts`` by position
    unless a capability retried the request or rejected a response.
    """
    attempts = group.attempts
    paired = len(group.exceptions) == len(attempts) and all(a.outcome == "error" for a in attempts)
    if paired:
        causes = [_cause(error) for error in group.exceptions]
    else:
        causes = [_attempt_cause(attempt.error) for attempt in attempts]
    return [
        _line(attempt.model_name, attempt.provider_name, cause)
        for attempt, cause in zip(attempts, causes, strict=True)
    ]


def _line(model_name: str, provider: str | None, cause: str) -> str:
    name = f"{model_name} ({provider})" if provider else model_name
    return f"- {name}: {' '.join(cause.split())}"


def _provider_of(model_name: str, model: Model) -> str | None:
    """The provider of the model that failed, or ``None`` rather than a wrong one.

    The name is unknown to the run when the error comes from another agent run inside a tool.
    """
    tried = model.models if isinstance(model, FallbackModel) else [model]
    providers = {m.system for m in tried if m.model_name == model_name}
    return providers.pop() if len(providers) == 1 else None


def _cause(error: Exception) -> str:
    if isinstance(error, ModelHTTPError):
        return f"{error.status_code}, {_provider_message(error.body) or _NO_MESSAGE}"
    return str(error) or _NO_MESSAGE


def _attempt_cause(error: str | None) -> str:
    """The cause read from an attempt's text, ``'ExceptionType: message'`` or the type alone."""
    if error is None:
        return "response rejected"
    _, _, message = error.partition(": ")
    if http_error := _HTTP_ERROR_TEXT.match(message):
        return http_error.group(1)
    return message or _NO_MESSAGE


def _provider_message(body: object) -> str | None:
    """The provider's own message, or ``None`` when the body holds none that can be read."""
    decoded = body
    if isinstance(body, str):
        try:
            decoded = from_json(body)
        except (ValueError, TypeError):  # TypeError: text that cannot be encoded as UTF-8
            return _plain_message(body)
    try:
        parsed = _ERROR_BODY.validate_python(decoded)
    except ValueError:
        return None
    detail = parsed.error if isinstance(parsed, _ErrorEnvelope) else parsed
    # google-genai wraps a reply that is not JSON as `{"message": <the raw text>}`.
    return _plain_message(detail.message)


def _plain_message(text: str) -> str | None:
    """The text itself, or ``None`` when it is blank, HTML or JSON, which is a raw body."""
    text = text.strip()
    return None if text.startswith(("<", "{", "[{")) else text or None
