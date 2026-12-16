"""The output tool's name.

Every structured output is served as one call to an output tool named
:data:`OUTPUT_TOOL_NAME`. When that call's arguments do not validate, pydantic-ai's stock retry
reports the errors. What the model must do about it, say resend everything, belongs in the
output model's own description, which the model reads on every turn.
"""

from typing import Final

OUTPUT_TOOL_NAME: Final = "final_result"
"""The name of the output tool every structured output is served through.

Persisted histories carry it: compaction recognises the answer by it, and the mock emits
its answer under it.
"""
