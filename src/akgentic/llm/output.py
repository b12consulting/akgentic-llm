"""The output tool's name, and an output type that words its own retry.

Every structured output is served as one call to an output tool named
:data:`OUTPUT_TOOL_NAME`. When that call's arguments do not validate, pydantic-ai's stock
retry names only the error, and a model reads that as a format fix rather than as "none of
it was used".

- :class:`WordedRetryOutput` — the base an output model subclasses to opt in. It says what
  the model is told when its reply could not be read (``unreadable_output_error``).
- :class:`WordedRetryCapability` — mounted by ``ReactAgent`` on every run, a no-op for any
  other output type.
"""

from dataclasses import dataclass
from typing import Any, Final

from pydantic import BaseModel, ValidationError
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.output import OutputContext

OUTPUT_TOOL_NAME: Final = "final_result"
"""The name of the output tool every structured output is served through.

Persisted histories carry it: compaction recognises the answer by it, and the mock emits
its answer under it.
"""


class WordedRetryOutput(BaseModel):
    """An output model that words the retry sent when it could not be read."""

    @classmethod
    def unreadable_output_error(cls, error: ValidationError) -> str:
        """The retry prompt when the reply could not be read.

        Args:
            error: The validation failure.

        Returns:
            Why the reply was rejected, one line per error, then how to resend.
        """
        lines = ["Your reply could not be read, so none of it was used."]
        lines += error_lines(error)
        lines.append(f"Send your whole reply again as one call to {OUTPUT_TOOL_NAME}.")
        return "\n".join(lines)


@dataclass
class WordedRetryCapability(AbstractCapability[Any]):
    """Retry an unreadable :class:`WordedRetryOutput` with its own wording."""

    # The Any below is pydantic-ai's own hook signature.
    async def on_output_validate_error(
        self,
        ctx: RunContext[Any],
        *,
        output_context: OutputContext,
        output: Any,
        error: ValidationError | ModelRetry,
    ) -> Any:
        """Retry an unreadable :class:`WordedRetryOutput` with its own wording.

        Raises:
            ModelRetry: ``output_type.unreadable_output_error(error)``, for a
                ``ValidationError`` on a :class:`WordedRetryOutput`.
            ValidationError | ModelRetry: ``error`` unchanged otherwise.
        """
        output_type = _worded_retry(output_context)
        if output_type is None or not isinstance(error, ValidationError):
            raise error
        raise ModelRetry(output_type.unreadable_output_error(error))


def _worded_retry(output_context: OutputContext) -> type[WordedRetryOutput] | None:
    output_type = output_context.output_type
    if isinstance(output_type, type) and issubclass(output_type, WordedRetryOutput):
        return output_type
    return None


def error_lines(error: ValidationError) -> list[str]:
    """One ``- loc: msg`` line per validation error, without the rejected input."""
    lines = []
    for detail in error.errors(include_url=False, include_context=False, include_input=False):
        where = ".".join(str(part) for part in detail["loc"])
        lines.append(f"- {where}: {detail['msg']}" if where else f"- {detail['msg']}")
    return lines
