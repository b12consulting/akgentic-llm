"""LLM provider factory functions and HTTP client utilities.

This module provides factory functions for creating LLM models and
HTTP clients with production-ready retry logic.

The HTTP client uses pydantic-ai's ``AsyncHTTPX2TenacityTransport`` with
``wait_retry_after`` to implement exponential backoff with jitter and
automatic ``Retry-After`` header support for transient failures (429, 5xx).
The LLM tier runs on ``httpx2``: the migrated provider SDKs reject a client
of the other stack at runtime, so one ``httpx2.AsyncClient`` serves every
provider builder below (ADR-020).

Supported LLM Providers:
    - OpenAI (GPT-4, GPT-4o, o1 series)
    - Azure OpenAI Service
    - Anthropic (Claude 3.5 Sonnet, etc.)
    - Anthropic Claude on Google Vertex AI
    - Google Gemini (Developer API and Vertex AI)
    - Mistral AI
    - NVIDIA NIM
    - OpenRouter (vendor/model routes, e.g. deepseek/deepseek-v4-flash-0731)

Example:
    >>> from akgentic.llm import ModelConfig, create_model
    >>> config = ModelConfig(provider="openai", model="gpt-4o")
    >>> client = create_http_client()
    >>> model = create_model(config, client)
    >>>
    >>> # Use with pydantic-ai
    >>> from pydantic_ai import Agent
    >>> agent = Agent(model, system_prompt="You are helpful")
    >>> result = await agent.run("Hello!")
"""

import logging
import os
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self, cast

import httpx2
from pydantic import BaseModel, ValidationError
from pydantic_ai import NativeOutput
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.retries import AsyncHTTPX2TenacityTransport, RetryConfig, wait_retry_after
from pydantic_ai.settings import ModelSettings
from tenacity import retry_if_exception, stop_after_attempt, wait_random_exponential

from .config import ModelConfig, _supports_native_output

if TYPE_CHECKING:
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.models.openai import (
        OpenAIChatModel,
        OpenAIChatModelSettings,
        OpenAIResponsesModel,
        OpenAIResponsesModelSettings,
    )
    from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings

logger = logging.getLogger(__name__)


_RETRYABLE_NETWORK_ERRORS = (
    httpx2.ConnectError,
    httpx2.RemoteProtocolError,
    httpx2.ReadError,
    httpx2.WriteError,
)


class _ProviderErrorDetail(BaseModel):
    """The ``error`` object of a provider's JSON error body; only ``type`` is read."""

    type: str | None = None


class _ProviderErrorBody(BaseModel):
    """A provider's JSON error body, in the ``{"error": {...}}`` shape OpenAI uses."""

    error: _ProviderErrorDetail | None = None


def _is_insufficient_quota(response: httpx2.Response) -> bool:
    """Return True if the body says ``error.type == "insufficient_quota"`` (no credits left).

    Never raises, because it runs inside the retry predicate: a body that was never
    read, or is empty, not JSON, or shaped otherwise, is not a quota error.
    """
    try:
        parsed = _ProviderErrorBody.model_validate_json(response.content)
    except (httpx2.ResponseNotRead, ValidationError):
        return False
    return parsed.error is not None and parsed.error.type == "insufficient_quota"


def _is_retryable_http_error(exc: BaseException) -> bool:
    """Return True if the exception represents a retryable failure.

    Retries on:
    - HTTP 429 (rate limit) and 5xx (server errors)
    - Transient network errors: ConnectError, RemoteProtocolError, ReadError, WriteError

    Does NOT retry on 4xx client errors (except 429) or timeouts, nor on a 429 whose
    body says ``error.type == "insufficient_quota"``: a billing failure, which no
    amount of waiting fixes.

    Args:
        exc: The exception to evaluate.

    Returns:
        True if the request should be retried, False otherwise.
    """
    if isinstance(exc, _RETRYABLE_NETWORK_ERRORS):
        return True
    if not isinstance(exc, httpx2.HTTPStatusError):
        return False
    status = exc.response.status_code
    if status == 429 and _is_insufficient_quota(exc.response):
        return False
    return _is_retryable_status(status)


def _is_retryable_status(status: int) -> bool:
    """Return True for the HTTP statuses the retry policy retries: 429 and 5xx."""
    return status == 429 or 500 <= status < 600


def _raise_for_retryable_status(response: httpx2.Response) -> None:
    """Raise ``httpx2.HTTPStatusError`` for a retryable status, and only for one.

    The transport's ``validate_response`` hook. Retrying needs an exception, so a
    429 or 5xx is raised here for the retry policy to catch. Any other status is
    returned to the caller untouched, with its body unread: the provider SDK then
    reads it and raises its own typed error with the server's message (an Azure
    content-filter refusal, a schema error, an over-long context). Raised here,
    the transport would close the response first, and every one of them would
    reach the caller as a bodiless ``HTTPStatusError``, which the OpenAI SDK
    reports as a connection error.
    """
    if _is_retryable_status(response.status_code):
        response.raise_for_status()


class _WrappingTransport(httpx2.AsyncBaseTransport):
    """A transport over another one, to which it delegates its whole lifecycle."""

    def __init__(self, wrapped: httpx2.AsyncBaseTransport) -> None:
        self.wrapped = wrapped

    async def __aenter__(self) -> Self:
        await self.wrapped.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        await self.wrapped.__aexit__(exc_type, exc_value, traceback)

    async def aclose(self) -> None:
        await self.wrapped.aclose()


class _BufferErrorBody(_WrappingTransport):
    """Read the body of a retryable status, so it survives the retry layer closing it."""

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        response = await self.wrapped.handle_async_request(request)
        if _is_retryable_status(response.status_code):
            await response.aread()
        return response


class _ReturnFinalStatus(_WrappingTransport):
    """Return the last retryable status once retries are exhausted, instead of raising it."""

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        try:
            return await self.wrapped.handle_async_request(request)
        except httpx2.HTTPStatusError as exc:
            return exc.response


def get_output_type[T](
    config: ModelConfig, output_type: type[T] | None
) -> NativeOutput[T] | type[T] | None:
    """Get the appropriate output type wrapper for structured output based on provider.

    For providers with native structured output support (OpenAI, Azure, Anthropic,
    NVIDIA OpenAI models, and OpenRouter ``openai/gpt-``, ``google/gemini`` and
    ``x-ai/grok`` routes), returns ``NativeOutput[T]`` to leverage the provider's native function
    calling or tool use APIs for schema enforcement.

    For other providers (Claude on Vertex AI, Google Gemini, Mistral, non-OpenAI NVIDIA models,
    and every other OpenRouter route), returns the raw type to use pydantic-ai's prompt-based
    extraction fallback.

    For ``str`` result types (default case), always returns the raw type since
    structured output wrapping is not needed.

    For ``None`` output types, returns None.

    Args:
        config: LLM model configuration.
        output_type: The desired result type (a Pydantic model, primitive or None).

    Returns:
        ``NativeOutput[output_type]`` for native-capable providers with structured types,
        or raw ``output_type`` for str types or prompt-based extraction.

    Example:
        >>> from pydantic import BaseModel
        >>> class UserInfo(BaseModel):
        ...     name: str
        ...     age: int
        >>> config = ModelConfig(provider="openai", model="gpt-4o")
        >>> result_type = get_output_type(config, UserInfo)
        >>> type(result_type).__name__
        'NativeOutput'
        >>> config_google = ModelConfig(provider="google-gla", model="gemini-2.0-flash")
        >>> result_type_google = get_output_type(config_google, UserInfo)
        >>> result_type_google is UserInfo
        True
        >>> result_type_str = get_output_type(config, str)
        >>> result_type_str is str
        True

    Note:
        This function should be used by agent implementations to automatically
        select the optimal output strategy. Do not hardcode provider checks
        in consuming code — always delegate to this function.
    """
    # No wrapping needed for str result types
    if output_type is str or output_type is None:
        return output_type
    if _supports_native_output(config):
        return NativeOutput(output_type, strict=True)
    return output_type


def create_model_settings(config: ModelConfig) -> ModelSettings | None:
    """Create provider-aware ModelSettings from configuration.

    Builds model settings including temperature, max_tokens, and seed from
    the provided configuration. For providers without native structured output
    support, automatically disables parallel_tool_calls to prevent issues with
    prompt-based extraction.

    Args:
        config: LLM model configuration.

    Returns:
        ModelSettings instance with appropriate parameters, or None if no
        settings are configured.

    Example:
        >>> config = ModelConfig(
        ...     provider="google-gla",
        ...     model="gemini-2.0-flash",
        ...     temperature=0.7
        ... )
        >>> settings = create_model_settings(config)
        >>> settings["temperature"]
        0.7
        >>> settings["parallel_tool_calls"]
        False

    Note:
        The parallel_tool_calls parameter is automatically set to False for
        providers that don't support native structured output (google-gla,
        mistral, non-OpenAI NVIDIA models, and OpenRouter routes outside the
        ``openai/gpt-``, ``google/gemini`` and ``x-ai/grok`` families). This ensures correct
        behavior when using structured output via prompt-based extraction.
    """
    kwargs: dict[str, Any] = dict(cast(dict[str, Any], _build_core_settings(config) or {}))

    # Disable parallel tool calls for providers without native output support
    if not _supports_native_output(config):
        kwargs["parallel_tool_calls"] = False

    return cast(ModelSettings, kwargs) if kwargs else None


def create_http_client(
    timeout_s: float = 120.0,
    max_attempts: int = 5,
    exp_multiplier: float = 0.5,
    exp_max_s: float = 60.0,
    retry_after_cap_s: float = 300.0,
) -> httpx2.AsyncClient:
    """Create an async HTTP client with production-ready retry logic for LLM requests.

    Uses pydantic-ai's ``AsyncHTTPX2TenacityTransport`` with ``wait_retry_after`` to
    automatically retry transient failures using randomised exponential backoff
    while respecting ``Retry-After`` response headers.

    Retry Strategy:
        - Retries on HTTP 429 (rate limit) and 5xx (server errors)
        - Retries on transient network errors
            (ConnectError, RemoteProtocolError, ReadError, WriteError)
        - ``Retry-After`` header parsed and honoured (capped at ``retry_after_cap_s``)
        - Fallback: randomised exponential backoff with jitter
        - Fast-fail on 4xx errors other than 429 and on timeouts
        - A 429 whose body is ``error.type == "insufficient_quota"`` is not retried

    Timeout Behavior:
        All requests use ``timeout_s`` as a total per-request timeout.
        If the server does not respond within this duration the request
        raises ``httpx2.TimeoutException``.

    Error Handling:
        - 429 / 5xx → retried until ``max_attempts`` is exhausted, then the **last
          response is returned**, its body already read, so the provider SDK raises
          its own typed error with the server's message (pydantic-ai's
          ``ModelHTTPError``, on which a ``FallbackModel`` advances)
        - Any other non-2xx status (4xx other than 429) → returned as the response,
          not raised and not retried, so the provider SDK reads its body and raises
          its own typed error with the server's message
        - Timeout → ``httpx2.TimeoutException`` raised immediately

    A direct caller therefore receives an exhausted 429/5xx as a response, not an
    exception: the same contract a non-retryable 4xx already has. Within akgentic
    the client is only handed to provider SDKs.

    Args:
        timeout_s: Per-request timeout in seconds. Default: 120.0.
        max_attempts: Maximum total attempts (initial + retries). Default: 5.
        exp_multiplier: Base multiplier for randomised exponential backoff. Default: 0.5.
        exp_max_s: Maximum wait time between retries in seconds. Default: 60.0.
        retry_after_cap_s: Maximum seconds to honour a ``Retry-After`` header.
            Values above this cap are clamped. Default: 300.0.

    Returns:
        ``httpx2.AsyncClient`` configured with retry transport and timeout.
        Use as an async context manager to ensure proper connection cleanup.

    Example:
        >>> client = create_http_client(max_attempts=5, timeout_s=60.0)
        >>> async with client:
        ...     response = await client.post(
        ...         "https://api.openai.com/v1/chat/completions",
        ...         json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
        ...     )

    Note:
        The client must be used as an async context manager (``async with``) or
        explicitly closed via ``await client.aclose()`` to release connections.
    """
    transport = AsyncHTTPX2TenacityTransport(
        config=RetryConfig(
            retry=retry_if_exception(_is_retryable_http_error),
            wait=wait_retry_after(
                fallback_strategy=wait_random_exponential(
                    multiplier=exp_multiplier,
                    max=exp_max_s,
                ),
                max_wait=retry_after_cap_s,
            ),
            stop=stop_after_attempt(max_attempts),
            reraise=True,
        ),
        wrapped=_BufferErrorBody(httpx2.AsyncHTTPTransport()),
        validate_response=_raise_for_retryable_status,
    )

    return httpx2.AsyncClient(
        transport=_ReturnFinalStatus(transport),
        timeout=timeout_s,
    )


def _build_core_settings(config: ModelConfig) -> ModelSettings | None:
    """Build core ModelSettings from ModelConfig, omitting None values.

    Internal helper for temperature, max_tokens, and seed. Used by
    _build_openai_settings and provider factories.

    Args:
        config: LLM model configuration.

    Returns:
        ModelSettings instance if any parameters are set, else None.
    """
    kwargs: dict[str, Any] = {}
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    if config.max_tokens is not None:
        kwargs["max_tokens"] = config.max_tokens
    if config.seed is not None:
        kwargs["seed"] = config.seed
    return cast(ModelSettings, kwargs) if kwargs else None


def _build_openai_settings(config: ModelConfig) -> "OpenAIResponsesModelSettings | None":
    """Build OpenAIResponsesModelSettings from ModelConfig, including reasoning_effort.

    Delegates shared parameters (temperature, max_tokens, seed) to
    ``_build_core_settings`` and extends with OpenAI-specific fields.

    Args:
        config: LLM model configuration.

    Returns:
        OpenAIResponsesModelSettings instance if any parameters are set, else None.
    """
    from pydantic_ai.models.openai import OpenAIResponsesModelSettings  # noqa: PLC0415

    kwargs: dict[str, Any] = dict(cast(dict[str, Any], _build_core_settings(config) or {}))
    if config.reasoning_effort is not None:
        kwargs["openai_reasoning_effort"] = config.reasoning_effort
    return cast(OpenAIResponsesModelSettings, kwargs) if kwargs else None


def _build_openai_chat_settings(config: ModelConfig) -> "OpenAIChatModelSettings | None":
    """Build OpenAIChatModelSettings from ModelConfig, including reasoning_effort.

    Delegates shared parameters (temperature, max_tokens, seed) to
    ``_build_core_settings`` and extends with OpenAI-specific fields.

    Args:
        config: LLM model configuration.

    Returns:
        OpenAIChatModelSettings instance if any parameters are set, else None.
    """
    from pydantic_ai.models.openai import OpenAIChatModelSettings  # noqa: PLC0415
    kwargs: dict[str, Any] = dict(cast(dict[str, Any], _build_core_settings(config) or {}))
    if config.reasoning_effort is not None:
        kwargs["openai_reasoning_effort"] = config.reasoning_effort
    return cast(OpenAIChatModelSettings, kwargs) if kwargs else None


def _build_openrouter_settings(config: ModelConfig) -> "OpenRouterModelSettings | None":
    """Build OpenRouterModelSettings from ModelConfig, including host routing and reasoning.

    Delegates shared parameters (temperature, max_tokens, seed) to
    ``_build_core_settings``, adds ``openrouter_provider`` from
    ``config.openrouter_provider`` and ``openrouter_reasoning`` from
    ``config.reasoning_effort``. With neither — or an empty routing block, which
    pydantic-ai would drop anyway — the result is exactly ``_build_core_settings(config)``.

    pydantic-ai types ``OpenRouterReasoning.effort`` without ``max``, but OpenRouter
    accepts it and pydantic-ai forwards the dict verbatim as the request's ``reasoning``.

    Routing lives here, in the per-model factory, and never in ``create_model_settings``:
    run-level settings apply to every model of a fallback chain, which would pin every
    fallback to the primary's host.

    Args:
        config: LLM model configuration.

    Returns:
        OpenRouterModelSettings instance if any parameters are set, else None.
    """
    core = _build_core_settings(config)
    routing = (
        config.openrouter_provider.model_dump(exclude_none=True)
        if config.openrouter_provider is not None
        else {}
    )
    if not routing and config.reasoning_effort is None:
        return cast("OpenRouterModelSettings | None", core)
    kwargs: dict[str, Any] = dict(cast(dict[str, Any], core or {}))
    if routing:
        kwargs["openrouter_provider"] = routing
    if config.reasoning_effort is not None:
        kwargs["openrouter_reasoning"] = {"effort": config.reasoning_effort}
    return cast("OpenRouterModelSettings", kwargs)


def _create_openai_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> "OpenAIResponsesModel":
    """Create OpenAI responses model.

    Args:
        config: LLM model configuration.
        http_client: Async HTTP client with retry logic.

    Returns:
        Configured OpenAIResponsesModel instance.
    """
    from pydantic_ai.models.openai import OpenAIResponsesModel  # noqa: PLC0415
    from pydantic_ai.providers.openai import OpenAIProvider  # noqa: PLC0415

    provider = OpenAIProvider(http_client=http_client)
    provider.client.max_retries = 0
    return OpenAIResponsesModel(
        model_name=config.model,
        provider=provider,
        settings=_build_openai_settings(config),
    )


def _create_openai_chat_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> "OpenAIChatModel":
    """Create OpenAI chat model.

    Args:
        config: LLM model configuration.
        http_client: Async HTTP client with retry logic.

    Returns:
        Configured OpenAIChatModel instance.
    """
    from pydantic_ai.models.openai import OpenAIChatModel  # noqa: PLC0415
    from pydantic_ai.providers.openai import OpenAIProvider  # noqa: PLC0415

    provider = OpenAIProvider(http_client=http_client)
    provider.client.max_retries = 0
    return OpenAIChatModel(
        model_name=config.model,
        provider=provider,
        settings=_build_openai_chat_settings(config),
    )


def _create_azure_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> "OpenAIResponsesModel":
    """Create Azure OpenAI responses model.

    Uses the Azure OpenAI endpoint from ``AZURE_OPENAI_ENDPOINT`` env var,
    the API key from ``AZURE_OPENAI_API_KEY``, and the API version from
    ``OPENAI_API_VERSION``.

    Args:
        config: LLM model configuration.
        http_client: Async HTTP client with retry logic.

    Returns:
        Configured OpenAIResponsesModel instance pointing at Azure endpoint.

    Raises:
        ValueError: If ``AZURE_OPENAI_ENDPOINT`` environment variable is not set.
    """
    from pydantic_ai.models.openai import OpenAIResponsesModel  # noqa: PLC0415
    from pydantic_ai.providers.azure import AzureProvider  # noqa: PLC0415

    base_url = os.getenv("AZURE_OPENAI_ENDPOINT")
    if not base_url:
        raise ValueError(
            "AZURE_OPENAI_ENDPOINT environment variable is required for Azure provider"
        )
    provider = AzureProvider(azure_endpoint=base_url, http_client=http_client)
    provider.client.max_retries = 0
    return OpenAIResponsesModel(
        model_name=config.model,
        provider=provider,
        settings=_build_openai_settings(config),
    )


def _create_azure_chat_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> "OpenAIChatModel":
    """Create Azure OpenAI chat model.

    Uses the Azure OpenAI endpoint from ``AZURE_OPENAI_ENDPOINT`` env var,
    the API key from ``AZURE_OPENAI_API_KEY``, and the API version from
    ``OPENAI_API_VERSION``.

    Args:
        config: LLM model configuration.
        http_client: Async HTTP client with retry logic.

    Returns:
        Configured OpenAIChatModel instance pointing at Azure endpoint.

    Raises:
        ValueError: If ``AZURE_OPENAI_ENDPOINT`` environment variable is not set.
    """
    from pydantic_ai.models.openai import OpenAIChatModel  # noqa: PLC0415
    from pydantic_ai.providers.azure import AzureProvider  # noqa: PLC0415

    base_url = os.getenv("AZURE_OPENAI_ENDPOINT")
    if not base_url:
        raise ValueError(
            "AZURE_OPENAI_ENDPOINT environment variable is required for Azure provider"
        )
    provider = AzureProvider(azure_endpoint=base_url, http_client=http_client)
    provider.client.max_retries = 0
    return OpenAIChatModel(
        model_name=config.model,
        provider=provider,
        settings=_build_openai_chat_settings(config),
    )


def _build_anthropic_settings(config: ModelConfig) -> "AnthropicModelSettings | None":
    settings = cast("AnthropicModelSettings", dict(_build_core_settings(config) or {}))
    if config.reasoning_effort is not None:
        settings["anthropic_effort"] = config.reasoning_effort
    return settings or None


def _create_anthropic_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> "AnthropicModel":
    """Create Anthropic model.

    ``config.reasoning_effort`` maps to ``anthropic_effort``; the two share the same five
    levels. Models without effort support reject it at request time.

    Args:
        config: LLM model configuration.
        http_client: Async HTTP client with retry logic.

    Returns:
        Configured AnthropicModel instance.
    """
    from pydantic_ai.models.anthropic import AnthropicModel  # noqa: PLC0415
    from pydantic_ai.providers.anthropic import AnthropicProvider  # noqa: PLC0415

    provider = AnthropicProvider(http_client=http_client)
    provider.client.max_retries = 0
    return AnthropicModel(
        model_name=config.model,
        provider=provider,
        settings=_build_anthropic_settings(config),
    )


def _create_anthropic_vertex_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> "AnthropicModel":
    from anthropic import AsyncAnthropicVertex  # noqa: PLC0415
    from pydantic_ai.models.anthropic import AnthropicModel  # noqa: PLC0415
    from pydantic_ai.providers.anthropic import AnthropicProvider  # noqa: PLC0415

    project_id = os.getenv("ANTHROPIC_VERTEX_PROJECT_ID", "").strip()
    if not project_id:
        raise ValueError(
            "ANTHROPIC_VERTEX_PROJECT_ID is required for the anthropic-vertex provider"
        )
    region = os.getenv("CLOUD_ML_REGION", "").strip()
    if not region:
        raise ValueError("CLOUD_ML_REGION is required for the anthropic-vertex provider")

    client = AsyncAnthropicVertex(
        project_id=project_id,
        region=region,
        http_client=http_client,
        max_retries=0,
    )
    return AnthropicModel(
        model_name=config.model,
        provider=AnthropicProvider(anthropic_client=client),
        settings=_build_anthropic_settings(config),
    )


def _build_google_settings(config: ModelConfig) -> ModelSettings | None:
    settings = _build_core_settings(config)
    effort = config.reasoning_effort
    if effort is None:
        return settings
    if effort == "max":
        raise ValueError("Gemini does not support max reasoning_effort")

    model_id = config.model.rsplit("/", 1)[-1]
    if model_id.startswith(("gemini-4-hydrogen", "gemini-4-neon")):
        from google.genai.types import ThinkingLevel  # noqa: PLC0415
        from pydantic_ai.models.google import GoogleModelSettings  # noqa: PLC0415

        # Pydantic AI currently maps xhigh to HIGH; these models have a native XHIGH tier.
        google_settings = cast(GoogleModelSettings, dict(settings or {}))
        google_settings["google_thinking_config"] = {
            "thinking_level": ThinkingLevel(effort.upper())
        }
        return google_settings

    # Let Pydantic AI pick the supported level or token budget for the model.
    settings = settings or {}
    settings["thinking"] = effort
    return settings


def _create_google_vertex_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> Model:
    from pydantic_ai.models.google import GoogleModel  # noqa: PLC0415
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider  # noqa: PLC0415

    project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
    if not project:
        raise ValueError("GOOGLE_CLOUD_PROJECT is required for the google-vertex provider")
    location = os.getenv("GOOGLE_CLOUD_LOCATION", "").strip()
    if not location:
        raise ValueError("GOOGLE_CLOUD_LOCATION is required for the google-vertex provider")

    settings = _build_google_settings(config)
    return GoogleModel(
        model_name=config.model,
        provider=GoogleCloudProvider(project=project, location=location, http_client=http_client),
        settings=settings,
    )


def _create_google_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> Model:
    """Create Google Gemini model.

    Imports ``GoogleModel`` and ``GoogleProvider`` lazily to avoid a hard
    dependency on ``google-genai`` at module load time (the package has a
    transitive dependency on ``mcp`` which may not be installed or may conflict
    in some environments).

    Uses the API key from ``GOOGLE_API_KEY``, falling back to ``GEMINI_API_KEY``
    for backward compatibility.

    Args:
        config: LLM model configuration.
        http_client: Async HTTP client with retry logic.

    Returns:
        Configured GoogleModel instance.

    Raises:
        ValueError: If neither ``GOOGLE_API_KEY`` nor ``GEMINI_API_KEY`` is set.
    """
    from pydantic_ai.models.google import GoogleModel  # noqa: PLC0415
    from pydantic_ai.providers.google import GoogleProvider  # noqa: PLC0415

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY or GEMINI_API_KEY environment variable is required for Google provider"
        )
    settings = _build_google_settings(config)
    return GoogleModel(
        model_name=config.model,
        provider=GoogleProvider(api_key=api_key, http_client=http_client),
        settings=settings,
    )


def _create_mistral_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> "MistralModel":
    """Create Mistral model.

    Args:
        config: LLM model configuration.
        http_client: Async HTTP client with retry logic.

    Returns:
        Configured MistralModel instance.
    """
    from pydantic_ai.models.mistral import MistralModel  # noqa: PLC0415
    from pydantic_ai.providers.mistral import MistralProvider  # noqa: PLC0415

    settings = _build_core_settings(config)
    return MistralModel(
        model_name=config.model,
        provider=MistralProvider(http_client=http_client),
        settings=settings,
    )


def _create_nvidia_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> "OpenAIChatModel":
    """Create NVIDIA NIM model.

    Uses NVIDIA's OpenAI-compatible API via the ``NVIDIA_BASE_URL`` env var
    (defaults to ``https://integrate.api.nvidia.com/v1``).

    Args:
        config: LLM model configuration.
        http_client: Async HTTP client with retry logic.

    Returns:
        Configured OpenAIChatModel instance pointing at NVIDIA NIM endpoint.
    """
    from pydantic_ai.models.openai import OpenAIChatModel  # noqa: PLC0415
    from pydantic_ai.providers.openai import OpenAIProvider  # noqa: PLC0415

    settings = _build_openai_settings(config)
    base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    provider = OpenAIProvider(base_url=base_url, http_client=http_client)
    provider.client.max_retries = 0
    return OpenAIChatModel(
        model_name=config.model,
        provider=provider,
        settings=settings,
    )


def _create_openrouter_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> "OpenRouterModel":
    """Create OpenRouter model.

    Routes ``config.model`` (an OpenRouter ``vendor/model`` id) through the
    OpenRouter gateway. The API key comes from ``OPENROUTER_API_KEY``. Host routing
    comes from ``config.openrouter_provider`` and is per-model: each fallback entry is
    built here from its own config, so it routes independently of the primary.

    Args:
        config: LLM model configuration.
        http_client: Async HTTP client with retry logic.

    Returns:
        Configured OpenRouterModel instance.

    Raises:
        pydantic_ai.exceptions.UserError: If ``OPENROUTER_API_KEY`` is unset,
            or if ``config.model`` is not a ``vendor/model`` id.
    """
    from pydantic_ai.models.openrouter import OpenRouterModel  # noqa: PLC0415
    from pydantic_ai.providers.openrouter import OpenRouterProvider  # noqa: PLC0415

    settings = _build_openrouter_settings(config)
    provider = OpenRouterProvider(http_client=http_client)
    provider.client.max_retries = 0
    return OpenRouterModel(
        model_name=config.model,
        provider=provider,
        settings=settings,
    )


_PROVIDER_FACTORIES = {
    "openai": _create_openai_model,
    "openai-chat": _create_openai_chat_model,
    "azure": _create_azure_model,
    "azure-chat": _create_azure_chat_model,
    "anthropic": _create_anthropic_model,
    "anthropic-vertex": _create_anthropic_vertex_model,
    "google-gla": _create_google_model,
    "google-vertex": _create_google_vertex_model,
    "mistral": _create_mistral_model,
    "nvidia": _create_nvidia_model,
    "openrouter": _create_openrouter_model,
}


def _build_single_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient,
) -> Model:
    """Build one pydantic-ai model from one configuration.

    Shared by the primary model and by every fallback entry, so an unsupported
    provider fails identically wherever it appears in the chain.

    Args:
        config: LLM model configuration for this single model.
        http_client: Async HTTP client with retry logic.

    Returns:
        Configured pydantic-ai Model instance.

    Raises:
        ValueError: If provider is not supported.
        pydantic_ai.exceptions.UserError: If an ``openrouter`` entry has no
            ``OPENROUTER_API_KEY`` or a model id without a ``vendor/`` prefix.
    """
    factory = _PROVIDER_FACTORIES.get(config.provider)
    if factory is None:
        supported = ", ".join(_PROVIDER_FACTORIES.keys())
        raise ValueError(
            f"Unsupported provider: {config.provider}. Supported providers: {supported}"
        )

    # The provider factory callables are typed loosely (resolve to `object`);
    # each genuinely returns a pydantic-ai `Model` at runtime.
    return cast(Model, factory(config, http_client))


def create_model(
    config: ModelConfig,
    http_client: httpx2.AsyncClient | None = None,
) -> Model:
    """Create pydantic-ai model from configuration.

    Factory function that instantiates the appropriate pydantic-ai model
    based on provider configuration. Supports provider-agnostic configuration
    for maximum flexibility.

    Supported Providers:
        - openai: OpenAI models via the Responses API (GPT-4, GPT-4o, o1, etc.)
        - openai-chat: OpenAI models via the legacy Chat Completions API
        - azure: Azure OpenAI Service via the Responses API
        - azure-chat: Azure OpenAI Service via the legacy Chat Completions API
        - anthropic: Anthropic models (Claude 3.5 Sonnet, etc.)
        - anthropic-vertex: Anthropic Claude on Google Vertex AI via ADC
        - google-gla: Google Gemini via the Developer API
        - google-vertex: Google Gemini on Vertex AI via ADC
        - mistral: Mistral AI models
        - nvidia: NVIDIA NIM models
        - openrouter: OpenRouter gateway (vendor/model ids, OPENROUTER_API_KEY)

    Fallback chain:
        When ``config.fallback_models`` is non-empty, the primary model and every
        entry of the chain are built the same way and handed to pydantic-ai's
        ``FallbackModel`` in declaration order. ``FallbackModel`` is itself a
        ``Model``, so nothing at the call site changes. ``fallback_on`` is left at
        pydantic-ai's default, ``(ModelAPIError,)`` — rate limits, auth failures,
        5xx and API-layer timeouts. An empty chain (the default) returns the
        primary model unwrapped.

        Every entry is built eagerly here, not on the first primary failure, so a
        misconfigured entry fails at construction rather than mid-run. The cost is
        that each entry's environment must already be satisfied: an ``azure`` entry
        needs ``AZURE_OPENAI_ENDPOINT`` even while the primary is healthy, and an
        ``openrouter`` entry needs ``OPENROUTER_API_KEY``.

    Retries:
        Every Stainless SDK client (openai, openai-chat, azure, azure-chat,
        anthropic, nvidia, openrouter) gets ``max_retries = 0``, so the transport
        from ``create_http_client()`` is the only retry layer.

    Args:
        config: LLM model configuration.
        http_client: Optional async HTTP client with retry logic. If None,
            creates a default client via ``create_http_client()``.

    Returns:
        Configured pydantic-ai Model instance — a ``FallbackModel`` wrapping the
        chain when ``config.fallback_models`` is non-empty, otherwise the primary
        provider model itself.

    Raises:
        ValueError: If the provider of the primary model or of any fallback
            entry is not supported, or if a provider factory rejects that
            entry's environment (for example a missing ``AZURE_OPENAI_ENDPOINT``).
        pydantic_ai.exceptions.UserError: If an ``openrouter`` entry has no
            ``OPENROUTER_API_KEY`` or a model id without a ``vendor/`` prefix.

    Example:
        >>> from akgentic.llm import ModelConfig, create_model
        >>> config = ModelConfig(
        ...     provider="openai",
        ...     model="gpt-4o",
        ...     temperature=0.7,
        ...     max_tokens=1000
        ... )
        >>> model = create_model(config)
        >>> # Use with pydantic-ai Agent
        >>> from pydantic_ai import Agent
        >>> agent = Agent(model, system_prompt="You are helpful")
        >>> result = await agent.run("Hello!")

    Note:
        The reasoning_effort parameter is mapped to ``openai_reasoning_effort`` for
        OpenAI-compatible providers (openai, openai-chat, azure, azure-chat, nvidia), to
        ``openrouter_reasoning`` for OpenRouter, to ``anthropic_effort`` for Anthropic
        (direct and Vertex), and to thinking levels or budgets for supported Gemini models
        (Developer API and Vertex). Mistral ignores it.
    """
    if http_client is None:
        http_client = create_http_client()

    primary = _build_single_model(config, http_client)
    if not config.fallback_models:
        return primary

    fallbacks = [_build_single_model(entry, http_client) for entry in config.fallback_models]
    return FallbackModel(primary, *fallbacks)
