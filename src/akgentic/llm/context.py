"""Context management for LLM conversation history."""

import hashlib
import logging
from collections.abc import Sequence
from typing import Literal

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    SystemPromptPart,
    UserPromptPart,
)

from akgentic.llm.compaction import _drop_orphan_tool_results, _is_system_message
from akgentic.llm.event import (
    ContextObserver,
    LlmContextClearedEvent,
    LlmContextCompactedEvent,
    LlmMessageEvent,
    LlmSystemPromptEvent,
    LlmUsageEvent,
    SystemPromptPartSnapshot,
    ToolCallEvent,
    ToolReturnEvent,
)
from akgentic.llm.pricing import estimate_cost

logger = logging.getLogger(__name__)

# Every `part_kind` default declared in the installed pydantic-ai-slim 2.65
# `pydantic_ai/messages.py`. Typed tool parts (tool search, capability load) subclass
# `ToolCallPart` / `ToolReturnPart` and keep `tool-call` / `tool-return`; their union
# discriminator tags are not part kinds. Drift is caught by the test suite, which
# enumerates the installed library against this set — not by a raise inside a run:
# `_emit_tool_events` logs an unknown kind once and skips it (ADR-026 D2).
type PartKind = Literal[
    "system-prompt",
    "user-prompt",
    "tool-return",
    "builtin-tool-return",
    "retry-prompt",
    "retry-feedback",
    "instruction",
    "instruction-delta",
    "tool-availability-delta",
    "capability-load-delta",
    "model-settings-delta",
    "instruction-digest",
    "instruction-baseline",
    "text",
    "thinking",
    "compaction",
    "file",
    "speech",
    "tool-call",
    "builtin-tool-call",
]

# The only two values `ModelRequest.kind` / `ModelResponse.kind` can hold.
type MessageKind = Literal["request", "response"]

# Single source of truth for the "system-prompt" part_kind literal, shared by
# `_emit_tool_events`'s no-op branch and `_snapshot_system_parts`'s filter. Narrowly
# typed (not the broad `PartKind`) so mypy still narrows the discriminated union at
# the `_snapshot_system_parts` equality check below.
_SYSTEM_PROMPT_PART_KIND: Literal["system-prompt"] = "system-prompt"

# PartKind members that emit no tool event — an explicit no-op in `_emit_tool_events`,
# never a silent fallthrough. `retry-feedback` is an output retry, never bound to a tool
# call; `retry-prompt` lands here only when it carries no `tool_name` (an output retry
# in a history persisted before pydantic-ai 2.60).
_NON_TOOL_PART_KINDS: frozenset[PartKind] = frozenset(
    {
        _SYSTEM_PROMPT_PART_KIND,
        "user-prompt",
        "builtin-tool-return",
        "retry-prompt",
        "retry-feedback",
        "instruction",
        "instruction-delta",
        "tool-availability-delta",
        "capability-load-delta",
        "model-settings-delta",
        "instruction-digest",
        "instruction-baseline",
        "text",
        "thinking",
        "compaction",
        "file",
        "speech",
        "builtin-tool-call",
    }
)


class ContextManager:
    """Manages LLM conversation context.

    Features:
    - Message history tracking
    - Observer pattern for notifications
    - Sliding window with system message preservation

    Observer Behavior:
    - Observers are notified synchronously
    - Exceptions from observers propagate to caller
    - Use try/except in observer methods if exceptions should not interrupt operations

    Example:
        >>> from akgentic.llm import ContextManager
        >>> from pydantic_ai.messages import ModelRequest, UserPromptPart
        >>>
        >>> manager = ContextManager(max_messages=10)
        >>> manager.add_message(ModelRequest(parts=[UserPromptPart(content="Hello")]))
    """

    def __init__(
        self,
        max_messages: int | None = None,
        price_models: dict[str, str] | None = None,
    ) -> None:
        """Initialize context manager.

        Args:
            max_messages: Maximum messages to keep (None = unlimited).
                System messages are always preserved.
            price_models: Returned model name -> model to price it as; names not in it
                are priced as themselves.

        Raises:
            ValueError: If max_messages is negative.
        """
        if max_messages is not None and max_messages < 0:
            raise ValueError(f"max_messages must be non-negative, got {max_messages}")
        self._max_messages = max_messages
        self._price_models = price_models or {}
        self._messages: list[ModelMessage] = []
        self._observers: list[ContextObserver] = []
        self._last_system_prompt_hash: str | None = None
        self._pending_user_prompts: list[str] = []
        self._last_input_tokens: int | None = None
        self._warned_part_kinds: set[str] = set()

    @property
    def messages(self) -> list[ModelMessage]:
        """Get current message history.

        Returns a shallow copy to prevent external mutation.

        Returns:
            Copy of current messages
        """
        return list(self._messages)

    @property
    def last_input_tokens(self) -> int | None:
        """Provider-reported ``input_tokens`` of the last usage-bearing response.

        Tracks the most recent ``ModelResponse``'s prompt size — in a multi-step
        run the final request already reflects the whole accumulated history, so
        this is the size that re-enters the next turn. The usage-based
        auto-trigger reads it (no ``tiktoken``). ``None`` before any usage.
        """
        return self._last_input_tokens

    def _notify(self, event: object) -> None:
        """Notify all observers with a domain event.

        Args:
            event: Domain event to broadcast
        """
        for observer in self._observers:
            observer.notify_event(event)

    def add_message(self, message: ModelMessage) -> None:
        """Add a message to context.

        Appends message, applies sliding window if configured,
        and notifies observers. Emits ``LlmMessageEvent`` first, then
        any tool-related events (``ToolCallEvent``, ``ToolReturnEvent``),
        and finally ``LlmUsageEvent`` for ``ModelResponse`` messages with usage data.

        Args:
            message: Message to add
        """
        self._messages.append(message)
        self._apply_window()
        self._notify(LlmMessageEvent(message=message))
        self._emit_tool_events(message)
        self._emit_usage_event(message)

    def append_user_prompt(self, entry: str) -> None:
        """Append user-role text to the context, respecting pydantic-ai's first-run rule.

        The one way to put a user-role turn into the context outside a run. Named
        for what it does rather than for a caller: the entries are operator
        actions (``/compact``, ``/clear``), context-update blocks composed from
        tool state, and whatever else a consumer needs the model to read as
        having come from the user side. The previous name, ``record_operator_action``,
        described only the first of those and had stopped being true.

        pydantic-ai injects its registered ``@system_prompt`` functions only when
        the ``message_history`` it is handed arrives empty (``if not messages``).
        It never *adds* a missing system prompt to a non-empty history. That
        couples how an entry may be recorded to whether the run buffer has been
        materialized yet:

        - **After the first run** a system-bearing ``ModelRequest`` already exists
          in ``_messages``, so appending a bare user-role ``ModelRequest`` is safe:
          it emits an ``LlmMessageEvent`` and becomes visible in the next run's
          history without affecting injection.
        - **Before the first run** ``_messages`` is empty. Appending a system-less
          ``ModelRequest`` here would make the next run's ``message_history``
          non-empty and **suppress** system-prompt injection, leaving the agent's
          first turn blind to its backstory/date/roster/mailbox. So the entry is
          buffered instead, and ``ReactAgent.run`` folds it into the next run's
          ``user_prompt`` (keeping ``message_history`` empty).

        Args:
            entry: The fully formatted text to add, rendered by the caller.
        """
        if self._messages:
            self.add_message(ModelRequest(parts=[UserPromptPart(content=entry)]))
        else:
            self._pending_user_prompts.append(entry)

    def drain_pending_user_prompts(self) -> list[str]:
        """Return the entries buffered before the first run, and clear the buffer.

        Returns them in the order they were added, then resets the buffer to
        empty. ``ReactAgent.run`` calls this to fold the entries into the next
        run's ``user_prompt`` so they reach the model without suppressing
        system-prompt injection (see ``append_user_prompt``).

        Returns:
            The buffered entries, in the order they were added. Empty when
            nothing has been buffered.
        """
        pending = self._pending_user_prompts
        self._pending_user_prompts = []
        return pending

    def _emit_tool_events(self, message: ModelMessage) -> None:
        """Emit ToolCallEvent or ToolReturnEvent for tool-related message parts.

        Called after LlmMessageEvent is emitted. LlmMessageEvent ordering is guaranteed.
        Gracefully handles messages with no parts attribute.

        - ``tool-call`` → ``ToolCallEvent``.
        - ``tool-return`` → ``ToolReturnEvent`` with ``success`` true only when the
          part's ``outcome`` is ``'success'`` (``failed``, ``denied``, ``interrupted``
          and ``retried`` are failures).
        - ``retry-prompt`` with a ``tool_name`` → ``ToolReturnEvent(success=False)``;
          kept for histories persisted before pydantic-ai 2.60.
        - ``retry-feedback`` and every other ``PartKind`` member → nothing.
        - A kind outside ``PartKind`` is logged once per kind per ``ContextManager``
          at ``WARNING`` and skipped; processing continues with the next part.

        Args:
            message: Message whose parts are inspected for tool activity
        """
        run_id = str(message.run_id)
        for part in getattr(message, "parts", []):
            match part.part_kind:
                case "tool-call":
                    self._notify(
                        ToolCallEvent(
                            run_id=run_id,
                            tool_name=part.tool_name,
                            tool_call_id=part.tool_call_id,
                            arguments=(
                                part.args if isinstance(part.args, str) else part.args_as_json_str()
                            ),
                        )
                    )
                case "tool-return":
                    self._notify(
                        ToolReturnEvent(
                            run_id=run_id,
                            tool_name=part.tool_name,
                            tool_call_id=part.tool_call_id,
                            success=part.outcome == "success",
                        )
                    )
                # Deprecated since pydantic-ai 2.60, which records a tool retry as a
                # `tool-return` with `outcome='retried'`. Kept for histories persisted
                # before the upgrade: a hand-built legacy part still reaches here.
                case "retry-prompt" if part.tool_name is not None:
                    self._notify(
                        ToolReturnEvent(
                            run_id=run_id,
                            tool_name=part.tool_name,
                            tool_call_id=part.tool_call_id,
                            success=False,
                        )
                    )
                case k if k in _NON_TOOL_PART_KINDS:
                    pass
                case unknown:
                    self._warn_unknown_part_kind(unknown)

    def _warn_unknown_part_kind(self, kind: str) -> None:
        """Log a part kind outside ``PartKind`` once per kind for this context."""
        if kind in self._warned_part_kinds:
            return
        self._warned_part_kinds.add(kind)
        logger.warning(
            "Skipping message part with unrecognized part_kind %r: not a member of PartKind; "
            "no tool event emitted for it",
            kind,
        )

    def _emit_usage_event(self, message: ModelMessage) -> None:
        """Emit LlmUsageEvent for ModelResponse messages with usage data."""
        kind = getattr(message, "kind", None)
        if kind == "request":
            return
        if kind != "response":
            raise ValueError(f"Unrecognized message kind {kind!r}; not a member of MessageKind")
        usage = getattr(message, "usage", None)
        if usage is None:
            return
        # Last usage-bearing response wins; the final multi-step request already
        # reflects the whole history, so this is the size that re-enters next turn.
        self._last_input_tokens = usage.input_tokens
        # Priced once, here, with this response's own provider and token counts:
        # the stamp and the event fields must come from the same values.
        model_name = getattr(message, "model_name", None) or ""
        provider_name = getattr(message, "provider_name", None) or ""
        self._notify(
            LlmUsageEvent(
                run_id=str(getattr(message, "run_id", None) or ""),
                model_name=model_name,
                provider_name=provider_name,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                requests=usage.requests,
                estimated_cost_usd=estimate_cost(
                    self._price_models.get(model_name, model_name),
                    provider_name,
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.cache_read_tokens,
                    usage.cache_write_tokens,
                ),
            )
        )

    def record_system_prompt(
        self, run_id: str, messages: Sequence[ModelMessage] | None = None
    ) -> None:
        """Capture the effective system prompt for a run; emit if it changed.

        Scans the first ``ModelRequest`` of ``messages`` for ``SystemPromptPart``s,
        hashes the ordered ``(dynamic_ref, content)`` sequence, and emits an
        ``LlmSystemPromptEvent`` only when the hash differs from the last
        recorded one. Implements ADR-004 §2.

        Pass the run's own history: pydantic-ai re-renders dynamic parts into a
        **copy** of the first request in that list and never touches the
        caller's ``message_history`` (since pydantic-ai 2.56), so this context's
        stored first request keeps the rendering of the run that created it.
        ``messages`` defaults to this context's history, which is only current
        for the run that first stored the system prompt.

        No event is emitted when there is no first ``ModelRequest``, when it has
        no ``SystemPromptPart``s, or when the rendering is unchanged since the
        last recorded hash. See ADR-004 for the dedup rationale.

        Args:
            run_id: The ReactAgent run ID this rendering belongs to.
            messages: The history the run actually sent; defaults to this
                context's own.
        """
        snapshots = self._snapshot_system_parts(self._messages if messages is None else messages)
        if not snapshots:
            return
        content_hash = self._hash_parts(snapshots)
        if content_hash == self._last_system_prompt_hash:
            return
        self._notify(LlmSystemPromptEvent(run_id, tuple(snapshots), content_hash))
        self._last_system_prompt_hash = content_hash

    def seed_system_prompt_hash(self, content_hash: str | None) -> None:
        """Seed the dedup hash without notifying observers.

        Mirrors the ``restore`` contract: load persisted dedup state so an
        unchanged rendering does not re-emit after restoration, without firing
        observer events. Implements ADR-004 §3.

        Args:
            content_hash: The ``content_hash`` of the latest persisted
                ``LlmSystemPromptEvent``, or ``None`` to reset dedup state.
        """
        self._last_system_prompt_hash = content_hash

    @staticmethod
    def _snapshot_system_parts(
        messages: Sequence[ModelMessage],
    ) -> list[SystemPromptPartSnapshot]:
        """Snapshot the first ModelRequest's system parts, in model order.

        Args:
            messages: The history to scan.

        Returns:
            One snapshot per ``SystemPromptPart`` on the first ``ModelRequest``,
            in part order. Empty if there is no first ``ModelRequest`` or it has
            no system parts.
        """
        first_request = next((m for m in messages if isinstance(m, ModelRequest)), None)
        if first_request is None:
            return []
        return [
            SystemPromptPartSnapshot(dynamic_ref=part.dynamic_ref, content=part.content)
            for part in first_request.parts
            if part.part_kind == _SYSTEM_PROMPT_PART_KIND
        ]

    @staticmethod
    def _hash_parts(snapshots: list[SystemPromptPartSnapshot]) -> str:
        """Compute a stable, order-sensitive sha256 hex digest over snapshots.

        Each ``(dynamic_ref, content)`` pair is encoded with a length prefix so
        distinct sequences cannot collide on the same byte string. ``None`` and
        the empty string for ``dynamic_ref`` are disambiguated by a leading
        marker byte.

        Args:
            snapshots: System part snapshots, in model order.

        Returns:
            sha256 hex digest of the encoded sequence.
        """
        hasher = hashlib.sha256()
        for snap in snapshots:
            if snap.dynamic_ref is None:
                hasher.update(b"0")
            else:
                ref_bytes = snap.dynamic_ref.encode("utf-8")
                hasher.update(b"1")
                hasher.update(str(len(ref_bytes)).encode("ascii"))
                hasher.update(b":")
                hasher.update(ref_bytes)
            content_bytes = snap.content.encode("utf-8")
            hasher.update(str(len(content_bytes)).encode("ascii"))
            hasher.update(b":")
            hasher.update(content_bytes)
        return hasher.hexdigest()

    def _apply_window(self) -> None:
        """Apply sliding window to messages.

        Keeps most recent max_messages while preserving all system messages.
        System messages consume the budget: the retained total is capped at
        max_messages, so more system messages means fewer non-system ones kept.
        """
        if self._max_messages is None or len(self._messages) <= self._max_messages:
            return

        # Separate system and non-system messages
        system_msgs = [m for m in self._messages if _is_system_message(m)]
        non_system = [m for m in self._messages if not _is_system_message(m)]

        # Keep as many non-system messages as possible after system messages
        keep_non_system = max(0, self._max_messages - len(system_msgs))
        self._messages = system_msgs + non_system[-keep_non_system:]

    def subscribe(self, observer: ContextObserver) -> None:
        """Subscribe an observer to context events.

        Args:
            observer: Observer to add
        """
        self._observers.append(observer)

    def unsubscribe(self, observer: ContextObserver) -> None:
        """Unsubscribe an observer from context events.

        No-op if observer not present.

        Args:
            observer: Observer to remove
        """
        if observer in self._observers:
            self._observers.remove(observer)

    @staticmethod
    def fold_compaction(
        messages: list[ModelMessage], event: LlmContextCompactedEvent
    ) -> list[ModelMessage]:
        """Fold ``messages`` per ``event``; the mode is chosen by ``event.strategy_id``.

        ``"summarize"`` ⇒ a **part-level full-fold**: rebuild each system-bearing
        ``ModelRequest`` as system-parts-only, drop every non-system message, and insert
        the single ``"[Conversation summary] "`` request — post-fold context is
        ``[system parts] + [one summary]`` (ADR-010 §9). Any other strategy ⇒ the
        **count-based fold**: remove the first ``event.replaced_message_count``
        non-system messages (message-level system exemption — a mixed head keeps its
        fused ``UserPromptPart``) and insert the summary at the fold point. Both are
        pure and notify-free so the live ``compact`` path and replay fold
        byte-identically. A ``replaced_message_count <= 0`` event folds nothing.

        Args:
            messages: The history to fold.
            event: The compaction event carrying the summary, strategy id, and fold count.

        Returns:
            The folded history (a new list; the input is not mutated).
        """
        if event.replaced_message_count <= 0:
            return list(messages)
        if event.strategy_id == "summarize":
            return ContextManager._full_fold(messages, event.summary)
        return ContextManager._count_fold(messages, event)

    @staticmethod
    def _full_fold(messages: list[ModelMessage], summary: str) -> list[ModelMessage]:
        """Summarize fold: ``[system-parts-only head] + [one summary]`` (ADR-010 §9).

        Rebuilds every system-bearing request as system-parts-only (part-level
        exemption — strips a fused ``UserPromptPart``), drops all non-system content,
        and appends the single synthetic summary request. Nothing non-system survives,
        so no orphan-tool-result guard is needed.
        """
        folded: list[ModelMessage] = [
            ContextManager._system_parts_only(m) for m in messages if _is_system_message(m)
        ]
        folded.append(
            ModelRequest(parts=[UserPromptPart(content=f"[Conversation summary] {summary}")])
        )
        return folded

    @staticmethod
    def _system_parts_only(msg: ModelMessage) -> ModelMessage:
        """Rebuild a system-bearing ``ModelRequest`` keeping only its ``SystemPromptPart``s.

        Returns the original object when it is already system-only (identity preserved
        for replay-parity identity checks); otherwise a fresh ``ModelRequest`` with the
        fused non-system parts stripped.
        """
        if not isinstance(msg, ModelRequest):
            return msg
        system_parts = [p for p in msg.parts if isinstance(p, SystemPromptPart)]
        if len(system_parts) == len(msg.parts):
            return msg
        return ModelRequest(parts=system_parts)

    @staticmethod
    def _count_fold(
        messages: list[ModelMessage], event: LlmContextCompactedEvent
    ) -> list[ModelMessage]:
        """Count-based fold (sliding-window + custom count strategies).

        Removes the first ``event.replaced_message_count`` non-system messages, inserts
        one summary at the fold point, then drops any tool-result orphaned by the fold
        (message-level system exemption guards OpenAI's ``role=tool`` adjacency).
        """
        summary_msg = ModelRequest(
            parts=[UserPromptPart(content=f"[Conversation summary] {event.summary}")]
        )
        folded: list[ModelMessage] = []
        remaining = event.replaced_message_count
        inserted = False
        for msg in messages:
            if _is_system_message(msg):
                folded.append(msg)
                continue
            if remaining > 0:
                remaining -= 1
                if not inserted:
                    folded.append(summary_msg)
                    inserted = True
                continue
            folded.append(msg)
        return _drop_orphan_tool_results(folded)

    def compact(self, event: LlmContextCompactedEvent) -> None:
        """Fold the history per ``event`` and emit it (append-only persistence).

        Applies the shared mechanical fold, then notifies observers with the
        compaction event. The synthetic summary is derivable from the event, so
        no ``LlmMessageEvent`` is emitted for it — replaying both would
        double-apply on restore.

        Args:
            event: The compaction event produced by the strategy + agent.
        """
        self._messages = self.fold_compaction(self._messages, event)
        self._notify(event)

    def clear_context(self) -> int:
        """Wipe the conversation to empty and reset dedup state (event-based).

        Removes every message — the leading system ``ModelRequest`` included — so
        the next run's empty ``message_history`` makes pydantic-ai re-inject a
        fresh dynamic system prompt; resets the ADR-004 dedup hash so that
        rendering re-emits; emits ``LlmContextClearedEvent`` so replay diverges
        from neither. Fully synchronous — no LLM, no loop.

        Returns:
            The number of messages removed.
        """
        removed = len(self._messages)
        self._messages = []
        self.seed_system_prompt_hash(None)
        self._notify(LlmContextClearedEvent(None, removed))
        return removed

    def restore(self, messages: list[ModelMessage]) -> None:
        """Replace message history with the provided list.

        Bulk-restores context from persisted event history. Unlike
        ``add_message``, this method does **not** notify observers (restored
        messages are already persisted — re-emitting events would cause
        duplicates) and does **not** apply the sliding window (restored
        messages are the authoritative history).

        Args:
            messages: Messages to restore as the new history.
                A defensive copy is made so the caller's list is not shared.
        """
        self._messages = list(messages)

    def clear(self) -> None:
        """Clear all messages.

        Resets the message history to empty.
        """
        self._messages.clear()
