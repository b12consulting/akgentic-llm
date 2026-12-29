"""akgentic-llm: LLM integration layer for agent systems.

Clean abstraction for LLM providers with REACT pattern support,
context management, and comprehensive configuration.

Quick Start:
    >>> from akgentic.llm import ModelConfig, ReactAgentConfig, ReactAgent
    >>> config = ReactAgentConfig(
    ...     model_cfg=ModelConfig(provider="openai", model="gpt-4o"),
    ... )
    >>> agent = ReactAgent(config=config)
    >>> result = await agent.run("Hello!")

Key Concepts:
    - REACT pattern: Iterative agent execution with tool calls
    - RunUsageLimits: Per-run token/request budget, enforced by pydantic-ai
    - AgentUsageLimits: Agent-lifetime budget, enforced pre-flight on every run
    - RunUsageLimitError: A run-tier breach — recovered by default rather than
      raised. The mounted LimitRecoveryCapability decides the turn concludes, and
      run() returns that conclusion's answer; this class surfaces only when the
      seam declines (returns None) or the conclusion itself produces nothing usable
    - AgentUsageLimitError: An agent-tier breach — terminal, the agent is finished
    - UsageLimitError: Base of both; catch it to handle either tier, catch a
      subclass to react to one. The tiers are told apart by class, never by
      message text.
    - NoModelAnsweredError: The model, or every model of its fallback chain, failed;
      its text names each model tried and the cause
    - ContextManager: Message history tracking
    - LifetimeBudgetCapability / CompactionCapability / EventSourcingCapability /
      LimitRecoveryCapability: the run loop's agent-lifetime budget, its
      auto-compaction, its persistence and its run-tier recovery policy, each
      mountable a la carte on any bare pydantic-ai Agent. That is also ReactAgent's
      mount order.
    - ConclusionDecision: what LimitRecoveryCapability's handle_limit_exceeded seam
      returns to ask for a conclusion without function tools; None asks for none
    - PromptTemplate: Template-based prompts with parameter substitution
"""

from importlib import metadata as _metadata

from .agent import (
    AgentUsageLimitError,
    ModelSwitchError,
    ReactAgent,
    RunUsageLimitError,
    UsageLimitError,
    UserPrompt,
)
from .capabilities import (
    CompactionCapability,
    ConclusionDecision,
    EventSourcingCapability,
    LifetimeBudgetCapability,
    LimitRecoveryCapability,
)
from .compaction import (
    COMPACTION_STRATEGIES,
    SUMMARY_INSTRUCTIONS,
    CompactionResult,
    CompactionStrategy,
    create_compaction,
)
from .config import (
    AgentUsageLimits,
    CompactionConfig,
    HttpClientConfig,
    ModelConfig,
    OpenRouterRouting,
    ReactAgentConfig,
    RuntimeConfig,
    RunUsageLimits,
    UsageLimits,
    model_roster_key,
    normalize_model_roster,
    validate_unique_roster_keys,
)
from .context import ContextManager
from .event import (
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
from .model_failure import NoModelAnsweredError
from .output import OUTPUT_TOOL_NAME, OUTPUT_TOOL_RULE
from .pricing import (
    AgentUsageSummary,
    ModelUsage,
    RunUsageSummary,
    aggregate_usage,
    estimate_cost,
)
from .prompts import (
    PromptTemplate,
    current_datetime_prompt,
    json_output_reminder_prompt,
)
from .providers import create_http_client, create_model, create_model_settings, get_output_type

__all__ = [
    # Configuration
    "ModelConfig",
    "OpenRouterRouting",
    "RunUsageLimits",
    "AgentUsageLimits",
    "UsageLimits",  # DEPRECATED alias of RunUsageLimits — removal not yet scheduled
    "RuntimeConfig",
    "HttpClientConfig",
    "ReactAgentConfig",
    "CompactionConfig",
    # The model-roster grammar and its guards — imported by sibling packages that
    # project a roster onto their own row types, so the key is spelled exactly once.
    "model_roster_key",
    "normalize_model_roster",
    "validate_unique_roster_keys",
    # Agent
    "ReactAgent",
    "UsageLimitError",  # base of both tiers — catch it to handle either
    "RunUsageLimitError",
    "AgentUsageLimitError",
    "NoModelAnsweredError",
    # The one refusal class of ReactAgent.switch_model — a ValueError subclass, so an
    # existing `except ValueError` still catches it.
    "ModelSwitchError",
    "UserPrompt",
    # Context
    "ContextManager",
    "ContextObserver",
    "LlmMessageEvent",
    "LlmUsageEvent",
    "LlmSystemPromptEvent",
    "SystemPromptPartSnapshot",
    "ToolCallEvent",
    "ToolReturnEvent",
    # Run-loop capabilities
    "LifetimeBudgetCapability",
    "CompactionCapability",
    "EventSourcingCapability",
    "LimitRecoveryCapability",
    "ConclusionDecision",
    # The output tool's name, and the discard rule at the head of its description
    "OUTPUT_TOOL_NAME",
    "OUTPUT_TOOL_RULE",
    # Compaction
    "LlmContextCompactedEvent",
    "LlmContextClearedEvent",
    "CompactionStrategy",
    "CompactionResult",
    "COMPACTION_STRATEGIES",
    "SUMMARY_INSTRUCTIONS",
    "create_compaction",
    # Prompts
    "PromptTemplate",
    "current_datetime_prompt",
    "json_output_reminder_prompt",
    # Pricing & Aggregation
    "AgentUsageSummary",
    "ModelUsage",
    "RunUsageSummary",
    "aggregate_usage",
    "estimate_cost",
    # Providers
    "create_model",
    "create_http_client",
    "create_model_settings",
    "get_output_type",
]

try:
    __version__ = _metadata.version("akgentic-llm")
except _metadata.PackageNotFoundError:  # pragma: no cover - source tree, never installed
    # Importing from a source tree that was never installed must not fail over a
    # version string. A hardcoded literal here is what drifted from pyproject.toml
    # for eight minor releases; the sentinel is unmistakably "not a real version".
    __version__ = "0.0.0+unknown"
