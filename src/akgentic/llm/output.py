"""The output tool's name, and the rule its description states.

Every structured output is served as one call to an output tool named
:data:`OUTPUT_TOOL_NAME`. When that call's arguments do not validate, pydantic-ai's stock retry
reports the errors. What the model must do about it, resend everything, is
:data:`OUTPUT_TOOL_RULE`: ``get_output_type`` puts it at the head of the tool's description, so
every output model states it, whatever its own docstring says, and the model reads it on every
turn.
"""

from typing import Final

OUTPUT_TOOL_NAME: Final = "final_result"
"""The name of the output tool every structured output is served through.

Persisted histories carry it: compaction recognises the answer by it, and the mock emits
its answer under it.
"""

OUTPUT_TOOL_RULE: Final = (
    "A call to this tool whose arguments cannot be read is discarded whole: nothing in it is "
    "kept. Send everything again in one corrected call"
)
"""The head of every output tool's description: an unreadable call is discarded, not merged.

pydantic-ai joins it to the output model's own docstring as ``"<rule>. <docstring>"``, hence no
final period. A docstring is not inherited, so this is the one place the rule cannot be lost: a
subclass without a docstring, or a custom output model, still carries it.
"""
