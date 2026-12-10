"""Drop-in mock for ``ReactAgent`` driven by a YAML state machine.

Implements ADR-007 §2–§5. ``MockReactAgent`` reproduces a recorded scenario's
routing and LLM event stream at zero token cost: it owns a real
``ContextManager`` and feeds synthetic pydantic-ai messages through it, so a
subscribed observer sees the same event sequence a real run would emit — but no
model or provider is ever built and no real tool is invoked.
"""

import asyncio
import logging
import re
import uuid
from collections.abc import Sequence
from typing import Any, TypeGuard

from pydantic_ai import AgentCapability
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.usage import RequestUsage

from akgentic.llm.agent import ModelSwitchError
from akgentic.llm.capabilities import LimitRecoveryCapability
from akgentic.llm.config import ModelConfig
from akgentic.llm.context import ContextManager
from akgentic.llm.event import ContextObserver, LlmMessageEvent
from akgentic.llm.loadtest.scenario import (
    AgentScript,
    ScenarioState,
    ToolStub,
    _resolve_scenario_ref,
    load_scenario,
)
from akgentic.llm.output import OUTPUT_TOOL_NAME

logger = logging.getLogger(__name__)

_OUTPUT_TOOL_RETURN = "Final result processed."
"""What pydantic-ai returns to a successful output-tool call, read off a real run."""


class MockProviderReachedError(RuntimeError):
    """Raised if a provider factory is reached during a mock run (zero-egress guard)."""


class MockReactAgent:
    """Transparent ``ReactAgent`` replacement backed by a scenario state machine."""

    def __init__(
        self,
        config: Any,
        deps_type: type[Any] | None = None,
        tools: list[Any] | None = None,
        toolsets: list[Any] | None = None,
        result_type: type[Any] = str,
        observer: ContextObserver | None = None,
        capabilities: Sequence[AgentCapability[Any]] | None = None,
        limit_recovery: LimitRecoveryCapability | None = None,
    ) -> None:
        """Mirror ``ReactAgent.__init__`` without building a model or provider.

        ``_model``/``_http_client`` stay ``None`` (zero-token guarantee). The
        scenario is resolved from ``config`` and loaded eagerly.

        Args:
            capabilities: Accepted and ignored — the mock never builds a
                ``pydantic_ai.Agent``, so there is nothing to forward this to.
                None of ``ReactAgent``'s five mounts has a client to be here —
                ``LimitRecoveryCapability`` for the reason given under
                ``limit_recovery`` below; ``WordedRetryCapability`` because it words
                the retry of an output that could not be read, and this class builds
                its output object from the scenario, so it never has one to retry;
                and for the other three:
                what ``EventSourcingCapability`` does for a real run — hand every
                message to ``ContextManager.add_message()`` — this class already
                does directly from ``_emit_request`` / ``_emit_tool_call`` /
                ``_emit_tool_return`` / ``_emit_final_response``, so it is its own
                event source rather than a client of one; and ``CompactionCapability``'s gate reads
                provider-reported input tokens, which every response emitted here
                reports as ``RequestUsage()`` — zero, so the gate cannot arm.
                ``LifetimeBudgetCapability`` is the one real divergence: no
                agent-lifetime budget is enforced here, so an
                ``agent_request_limit`` that stops the real class after N runs
                does not stop the mock.
            limit_recovery: Accepted and ignored, mirroring ``capabilities`` above.
                The mock raises no usage-limit error on any path — no run-tier
                budget is enforced here at all — so there is no breach for a
                recovery policy to decide about, and nothing to mirror beyond the
                keyword itself.
        """
        # The mock owns its loop too (drop-in parity over the ReactAgent close
        # surface): build no client/model, so loop creation can go first.
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._closed = False

        self._config = config
        self._deps_type = deps_type
        self._result_type = result_type
        self._model: Any = None
        self._http_client: Any = None

        self._context = ContextManager()
        if observer:
            self._context.subscribe(observer)

        self._scenario = load_scenario(_resolve_scenario_ref(config))
        self._consumed: set[int] = set()
        self._run_id: str = str(uuid.uuid4())

    # --- model/provider guard ------------------------------------------------

    def _build_model(self) -> Any:
        """Guard: a mock run must never reach a provider factory."""
        raise MockProviderReachedError(
            "MockReactAgent must never build a model or contact a provider"
        )

    # --- run -----------------------------------------------------------------

    async def run(
        self, user_prompt: Any, deps: Any = None, output_type: type[Any] | None = None
    ) -> Any:
        """Replay the matching state's event stream and return its output."""
        return await self._replay(user_prompt, deps, output_type, with_tools=True)

    async def _replay(
        self, prompt: Any, deps: Any, output_type: type[Any] | None, *, with_tools: bool
    ) -> Any:
        """Select, emit and consume one state — the turn body both entry points share.

        ``with_tools`` is the *only* difference between a ``run()`` and a
        conclusion, so the two keep one body: a step added to a turn here (an event,
        a context write, a usage fold) reaches both, which is the drop-in parity
        this class exists for. Two copies would let the conclusion drift silently —
        the signature-equality test in the suite cannot see a missing emit.
        """
        self._run_id = str(uuid.uuid4())
        name = self._agent_name(deps)
        script = self._scenario.agents[name]
        state = self._select_state(script, prompt)
        self._emit_request(prompt)
        if with_tools:
            for stub in state.tools:
                self._emit_tool_call(stub)
                self._emit_tool_return(stub)
        output = self._build_output(state, output_type)
        self._emit_final_response(state, output_type, output)
        await self._sleep(self._latency_ms(state))
        return output

    def run_sync(
        self, user_prompt: Any, deps: Any = None, output_type: type[Any] | None = None
    ) -> Any:
        """Synchronous wrapper around :meth:`run` (mirrors ``ReactAgent.run_sync``).

        Always runs on the mock's own loop; there is no ``asyncio.run()``
        fallback. Raises once the agent has been closed.

        Raises:
            RuntimeError: If the agent has been closed.
        """
        if self._closed or self._loop.is_closed():
            raise RuntimeError("MockReactAgent is closed")
        return self._loop.run_until_complete(self.run(user_prompt, deps, output_type))

    async def conclude_without_tools(
        self, reason: str, *, deps: Any = None, output_type: type[Any] | None = None
    ) -> Any:
        """Replay a state's stream **without any function-tool events** (mirrors ``ReactAgent``).

        "No function tools" is what the real class achieves by overriding the toolset
        away; for the mock it is the same fact expressed in its own terms — the
        ``state.tools`` loop that :meth:`run` walks is simply skipped, so no
        function-tool ``ToolCallEvent`` / ``ToolReturnEvent`` is emitted. A structured
        conclusion still answers through the output tool, as a real one does. Everything
        else is a normal turn: the state is selected on ``reason`` and **consumed**, exactly
        as a ``run()`` would consume it. That is the honest mirror — a conclusion is
        a real turn, not a peek.

        No usage-limit exception is defined or raised here: there is exactly one
        definition of each tier class — in ``akgentic.llm.capabilities``, re-exported
        from ``akgentic.llm.agent`` — and none of them is here.
        """
        return await self._replay(reason, deps, output_type, with_tools=False)

    def conclude_without_tools_sync(
        self, reason: str, *, deps: Any = None, output_type: type[Any] | None = None
    ) -> Any:
        """Synchronous bridge around :meth:`conclude_without_tools`.

        Same shape as ``run_sync``: closed-agent guard, then ``run_until_complete``
        on the mock's own loop. No ``asyncio.run()`` fallback.

        Raises:
            RuntimeError: If the agent has been closed.
        """
        if self._closed or self._loop.is_closed():
            raise RuntimeError("MockReactAgent is closed")
        return self._loop.run_until_complete(
            self.conclude_without_tools(reason, deps=deps, output_type=output_type)
        )

    async def aclose(self) -> None:
        """No-op teardown (mirrors ``ReactAgent.aclose``; the mock holds no client)."""
        return None

    def close(self) -> None:
        """Synchronously tear the mock down; idempotent (mirrors ``ReactAgent.close``).

        Drives the no-op ``aclose()`` on the still-open loop, cancels stragglers,
        drains async generators and the default executor, then closes the loop in
        ``finally``. A second call is a harmless no-op; teardown failures are
        logged, never raised.
        """
        loop = self._loop
        if self._closed or loop.is_closed():
            return
        self._closed = True
        try:
            if not loop.is_running():
                loop.run_until_complete(self.aclose())  # 1. async resource teardown
                self._cancel_pending(loop)  # 2. cancel stragglers
                loop.run_until_complete(loop.shutdown_asyncgens())  # 3. drain async gens
                loop.run_until_complete(loop.shutdown_default_executor())
        except Exception:
            logger.warning("MockReactAgent.close() teardown failed", exc_info=True)
        finally:
            loop.close()  # 4. close the loop

    @staticmethod
    def _cancel_pending(loop: asyncio.AbstractEventLoop) -> None:
        """Cancel and await any tasks still pending on ``loop`` before close.

        Local copy of ``ReactAgent._cancel_pending`` — kept self-contained so the
        mock imports nothing from a sibling package (NFR1).
        """
        pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
        if not pending:
            return
        for task in pending:
            task.cancel()
        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

    # --- state selection -----------------------------------------------------

    @staticmethod
    def _agent_name(deps: Any) -> str:
        """Duck-type the agent name from ``deps.config.name`` (no agent import)."""
        return str(getattr(deps.config, "name"))

    def _select_state(self, script: AgentScript, user_prompt: Any) -> ScenarioState:
        """Return the first matching unconsumed state, else the agent's default."""
        prompt = self._prompt_text(user_prompt)
        for state in script.states:
            key = id(state)
            if key in self._consumed:
                continue
            if self._matches(state, prompt):
                self._consumed.add(key)
                return state
        return script.default

    @staticmethod
    def _prompt_text(user_prompt: Any) -> str:
        """Flatten a str or multimodal-list prompt to text for matching."""
        if isinstance(user_prompt, str):
            return user_prompt
        if isinstance(user_prompt, list):
            return " ".join(p for p in user_prompt if isinstance(p, str))
        return str(user_prompt)

    @staticmethod
    def _matches(state: ScenarioState, prompt: str) -> bool:
        """Evaluate a state's optional ``when`` matcher against ``prompt``."""
        spec = state.when
        if spec is None:
            return True
        if spec.contains is not None and spec.contains.lower() not in prompt.lower():
            return False
        if spec.regex is not None and re.search(spec.regex, prompt) is None:
            return False
        if spec.from_sender is not None and spec.from_sender not in prompt:
            return False
        return True

    # --- event emission (synthetic pydantic-ai messages) ---------------------

    def _emit_request(self, user_prompt: Any) -> None:
        """Push the inbound prompt as a ``ModelRequest(UserPromptPart)``."""
        content = self._prompt_text(user_prompt)
        self._context.add_message(
            ModelRequest(parts=[UserPromptPart(content=content)], run_id=self._run_id)
        )

    def _emit_tool_call(self, stub: ToolStub) -> None:
        """Push a ``ModelResponse(ToolCallPart)`` for a simulated tool call."""
        self._context.add_message(
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=stub.name,
                        args=stub.args,
                        tool_call_id=self._tool_call_id(stub),
                    )
                ],
                run_id=self._run_id,
            )
        )

    def _emit_tool_return(self, stub: ToolStub) -> None:
        """Push a ``ModelRequest(ToolReturnPart)`` with the canned tool result."""
        self._context.add_message(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name=stub.name,
                        content=stub.returns,
                        tool_call_id=self._tool_call_id(stub),
                    )
                ],
                run_id=self._run_id,
            )
        )

    def _emit_final_response(
        self,
        state: ScenarioState,
        output_type: type[Any] | None,
        # Any: _build_output's result, an instance of the caller's open output_type (any
        # type with model_validate) or the str answer.
        output: Any,
    ) -> None:
        """Push the final answer with zero-token usage, as a real run records it.

        A structured output is one call to the output tool, then its return; a ``str``
        answer is a ``TextPart``.
        """
        if not self._is_structured(output_type):
            parts: list[TextPart | ToolCallPart] = [TextPart(content=self._response_text(state))]
            self._context.add_message(self._final_response(parts))
            return
        call_id = f"mock-{OUTPUT_TOOL_NAME}-{self._run_id}"
        args = output.model_dump_json(by_alias=True)
        call = ToolCallPart(tool_name=OUTPUT_TOOL_NAME, args=args, tool_call_id=call_id)
        self._context.add_message(self._final_response([call]))
        self._context.add_message(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name=OUTPUT_TOOL_NAME,
                        content=_OUTPUT_TOOL_RETURN,
                        tool_call_id=call_id,
                    )
                ],
                run_id=self._run_id,
            )
        )

    def _final_response(self, parts: list[TextPart | ToolCallPart]) -> ModelResponse:
        """The final ``ModelResponse`` carrying ``parts``, with zero-token usage."""
        return ModelResponse(
            parts=parts,
            usage=RequestUsage(),
            model_name="mock",
            provider_name="mock",
            run_id=self._run_id,
        )

    # --- output --------------------------------------------------------------

    @staticmethod
    def _is_structured(output_type: type[Any] | None) -> TypeGuard[type[Any]]:
        """Whether ``output_type`` is answered as a structured output, not as text."""
        return (
            output_type is not None
            and output_type is not str
            and hasattr(output_type, "model_validate")
        )

    def _build_output(self, state: ScenarioState, output_type: type[Any] | None) -> Any:
        """Validate a structured ``output_type`` or return the response text."""
        if self._is_structured(output_type):
            messages = [m.model_dump() for m in state.respond.messages]
            return output_type.model_validate({"messages": messages})
        return state.respond.text or ""

    @staticmethod
    def _response_text(state: ScenarioState) -> str:
        """The ``TextPart`` of a ``str`` answer: the state's text, else its messages as JSON."""
        if state.respond.text is not None:
            return state.respond.text
        from pydantic import TypeAdapter  # noqa: PLC0415

        adapter: TypeAdapter[Any] = TypeAdapter(list[dict[str, str]])
        messages = [m.model_dump() for m in state.respond.messages]
        return '{"messages": ' + adapter.dump_json(messages).decode("utf-8") + "}"

    # --- latency -------------------------------------------------------------

    def _latency_ms(self, state: ScenarioState) -> int:
        """Per-state latency, falling back to the scenario default."""
        if state.latency_ms is not None:
            return state.latency_ms
        return self._scenario.default_latency_ms

    @staticmethod
    async def _sleep(latency_ms: int) -> None:
        """Inject think-time; a zero/negative value adds no measurable delay."""
        if latency_ms > 0:
            await asyncio.sleep(latency_ms / 1000.0)

    # --- ids -----------------------------------------------------------------

    @staticmethod
    def _tool_call_id(stub: ToolStub) -> str:
        """Deterministic-per-instance tool call id matching call and return."""
        return f"mock-{stub.name}-{id(stub)}"

    # --- model roster: both readers answer, the switch refuses ---------------

    def active_model(self) -> ModelConfig:
        """The mock's configured model, read off ``config`` (drop-in parity)."""
        return self._config.model_cfg  # type: ignore[no-any-return]

    def model_roster(self) -> list[ModelConfig]:
        """The declared roster as a fresh list; empty when ``config`` declares none.

        ``getattr`` rather than an attribute read: ``config`` is duck-typed here, and a
        load-test caller's config need not carry a roster field at all.
        """
        return list(getattr(self._config, "model_roster", []))

    def switch_model(self, key: str) -> ModelConfig:
        """Always refuses — a mock cannot switch models (drop-in parity).

        Two independent reasons, both structural. The mock smuggles its **scenario path**
        through ``model_cfg.model`` and loads that scenario once, at construction, so a
        switch would leave the config naming one scenario while the state machine replays
        another — silently. And ``_model`` / ``_http_client`` are ``None`` by the
        zero-token guarantee, so there is no model to build and no client to build it on.

        Raises:
            ModelSwitchError: Always. The same class ``ReactAgent`` raises, imported
                rather than redefined, so one ``except`` catches both.
        """
        raise ModelSwitchError(
            f"cannot switch to '{key}': MockReactAgent replays a scenario bound to "
            "model_cfg.model at construction and builds no model, so switching is "
            "unavailable under the load-test flag"
        )

    # --- drop-in surface delegating to ContextManager ------------------------

    @property
    def context(self) -> ContextManager:
        """Underlying context manager (drop-in parity with ``ReactAgent.context``)."""
        return self._context

    def subscribe_context(self, observer: ContextObserver) -> None:
        """Subscribe an observer to context events."""
        self._context.subscribe(observer)

    def restore_context(self, events: list[Any]) -> None:
        """Restore LLM context from persisted events (mirrors ``ReactAgent``)."""
        messages = [
            e.event.message
            for e in events
            if hasattr(e, "event") and isinstance(e.event, LlmMessageEvent)
        ]
        self._context.restore(messages)

    def system_prompt(self, func: Any) -> Any:
        """No-op decorator: returns ``func`` unchanged (no model to register on)."""
        return func

    def tool(self, func: Any) -> Any:
        """No-op decorator: returns ``func`` unchanged (tools are simulated)."""
        return func
