"""Tests for HTTP client with retry logic and LLM provider factory (providers.py)."""

import json
from typing import Literal
from unittest.mock import MagicMock, patch

import httpx2
import pytest
from pydantic import BaseModel
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.retries import AsyncHTTPX2TenacityTransport

from akgentic.llm import config as config_module
from akgentic.llm import providers
from akgentic.llm.config import ModelConfig, OpenRouterRouting
from akgentic.llm.providers import (
    _is_retryable_http_error,
    _is_retryable_status,
    _raise_for_retryable_status,
    _supports_native_output,
    create_http_client,
    create_model,
    create_model_settings,
    get_output_type,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_status_error(
    status_code: int, headers: dict[str, str] | None = None, body: bytes | None = None
) -> httpx2.HTTPStatusError:
    """Build an httpx2.HTTPStatusError for a given status code, with an optional read body."""
    headers = headers or {}
    request = httpx2.Request("GET", "https://api.example.com/test")
    response = httpx2.Response(
        status_code=status_code, headers=headers, content=body, request=request
    )
    return httpx2.HTTPStatusError(f"HTTP {status_code}", request=request, response=response)


def _base_transport(client: httpx2.AsyncClient) -> httpx2.AsyncBaseTransport:
    """Return the transport at the bottom of ``create_http_client()``'s chain.

    Patching it keeps every request passing through the body buffer and the retry
    layer above it. Patching the buffer itself would take it out of the path.
    """
    outer = client._transport
    assert isinstance(outer, providers._ReturnFinalStatus)
    retrying = outer.wrapped
    assert isinstance(retrying, AsyncHTTPX2TenacityTransport)
    buffer = retrying.wrapped
    assert isinstance(buffer, providers._BufferErrorBody)
    return buffer.wrapped


class _TestModel(BaseModel):
    """Test Pydantic model for output type tests."""

    name: str
    value: int


# ---------------------------------------------------------------------------
# _supports_native_output unit tests
# ---------------------------------------------------------------------------


class TestSupportsNativeOutput:
    """Unit tests for _supports_native_output predicate (AC: 1)."""

    def test_openai_supports_native_output(self) -> None:
        """OpenAI provider supports native structured output."""
        config = ModelConfig(provider="openai", model="gpt-4o")
        assert _supports_native_output(config) is True

    def test_openai_chat_supports_native_output(self) -> None:
        """OpenAI chat (legacy Chat Completions) provider supports native output."""
        config = ModelConfig(provider="openai-chat", model="gpt-4o")
        assert _supports_native_output(config) is True

    def test_azure_supports_native_output(self) -> None:
        """Azure provider supports native structured output."""
        config = ModelConfig(provider="azure", model="gpt-4o")
        assert _supports_native_output(config) is True

    def test_azure_chat_supports_native_output(self) -> None:
        """Azure chat (legacy Chat Completions) provider supports native output."""
        config = ModelConfig(provider="azure-chat", model="gpt-4o")
        assert _supports_native_output(config) is True

    def test_anthropic_supports_native_output(self) -> None:
        """Anthropic provider supports native structured output."""
        config = ModelConfig(provider="anthropic", model="claude-3-5-sonnet-20241022")
        assert _supports_native_output(config) is True

    def test_nvidia_openai_model_supports_native_output(self) -> None:
        """NVIDIA with openai/* prefix supports native output."""
        config = ModelConfig(provider="nvidia", model="openai/gpt-4o-mini")
        assert _supports_native_output(config) is True

    def test_nvidia_non_openai_model_no_native_output(self) -> None:
        """NVIDIA with non-openai models does not support native output."""
        config = ModelConfig(provider="nvidia", model="meta/llama-3.1-70b-instruct")
        assert _supports_native_output(config) is False

    def test_openrouter_openai_route_supports_native_output(self) -> None:
        """OpenRouter openai/* route supports native output."""
        config = ModelConfig(provider="openrouter", model="openai/gpt-4o")
        assert _supports_native_output(config) is True

    def test_openrouter_google_route_supports_native_output(self) -> None:
        """OpenRouter google/* route supports native output."""
        config = ModelConfig(provider="openrouter", model="google/gemini-2.5-flash")
        assert _supports_native_output(config) is True

    def test_openrouter_xai_route_supports_native_output(self) -> None:
        """OpenRouter x-ai/* route supports native output."""
        config = ModelConfig(provider="openrouter", model="x-ai/grok-4")
        assert _supports_native_output(config) is True

    def test_openrouter_alias_marker_is_stripped(self) -> None:
        """A leading ~ alias marker does not hide the vendor prefix."""
        config = ModelConfig(provider="openrouter", model="~openai/gpt-4o-latest")
        assert _supports_native_output(config) is True

    def test_openrouter_tag_suffix_is_ignored(self) -> None:
        """A :tag suffix never affects the decision."""
        config = ModelConfig(provider="openrouter", model="openai/gpt-4o:nitro")
        assert _supports_native_output(config) is True

    @pytest.mark.parametrize(
        "model", ["openai/gpt-3.5-turbo", "openai/gpt-5.6-luna", "openai/gpt-oss-120b:free"]
    )
    def test_openrouter_gpt_route_supports_native_output(self, model: str) -> None:
        """Every GPT route is native, including future generations."""
        config = ModelConfig(provider="openrouter", model=model)
        assert _supports_native_output(config) is True

    @pytest.mark.parametrize(
        "model", ["google/gemma-4-31b-it", "~google/gemma-4-latest"]
    )
    def test_openrouter_open_weights_family_no_native_output(self, model: str) -> None:
        """An open-weights family under a native vendor stays prompt-based."""
        config = ModelConfig(provider="openrouter", model=model)
        assert _supports_native_output(config) is False

    def test_openrouter_aliased_deepseek_route_no_native_output(self) -> None:
        """An aliased non-listed vendor classifies like its vendor."""
        config = ModelConfig(provider="openrouter", model="~deepseek/deepseek-v4-flash-latest")
        assert _supports_native_output(config) is False

    def test_openrouter_deepseek_route_no_native_output(self) -> None:
        """OpenRouter deepseek/* route does not support native output."""
        config = ModelConfig(provider="openrouter", model="deepseek/deepseek-chat")
        assert _supports_native_output(config) is False

    def test_openrouter_anthropic_route_no_native_output(self) -> None:
        """OpenRouter anthropic/* route does not support native output."""
        config = ModelConfig(provider="openrouter", model="anthropic/claude-sonnet-4")
        assert _supports_native_output(config) is False

    def test_openrouter_qwen_route_no_native_output(self) -> None:
        """OpenRouter qwen/* route does not support native output."""
        config = ModelConfig(provider="openrouter", model="qwen/qwen3.8-flash")
        assert _supports_native_output(config) is False

    def test_openrouter_meta_route_no_native_output(self) -> None:
        """OpenRouter openrouter/* meta-routes do not support native output."""
        config = ModelConfig(provider="openrouter", model="openrouter/auto")
        assert _supports_native_output(config) is False

    def test_openrouter_unprefixed_model_no_native_output(self) -> None:
        """A model id without a vendor/ prefix has no known vendor."""
        config = ModelConfig(provider="openrouter", model="gpt-4o")
        assert _supports_native_output(config) is False

    def test_google_gla_no_native_output(self) -> None:
        """Google GLA provider does not support native output."""
        config = ModelConfig(provider="google-gla", model="gemini-2.0-flash")
        assert _supports_native_output(config) is False

    def test_mistral_no_native_output(self) -> None:
        """Mistral provider does not support native output."""
        config = ModelConfig(provider="mistral", model="mistral-large-latest")
        assert _supports_native_output(config) is False

    def test_single_definition_lives_in_config_module(self) -> None:
        """providers re-exports config's function object; a stale copy would fail this — AC 7.

        The predicate lives in config.py so ModelConfig's fallback-chain validators can
        call it without providers.py -> config.py -> providers.py cycling. Identity, not
        behaviour: a duplicated body left behind in providers.py passes every other test
        in this class and only diverges later, silently.
        """
        assert providers._supports_native_output is config_module._supports_native_output


# ---------------------------------------------------------------------------
# get_output_type unit tests
# ---------------------------------------------------------------------------


class TestGetOutputType:
    """Unit tests for get_output_type function (AC: 2)."""

    def test_openai_wraps_with_native_output(self) -> None:
        """OpenAI returns NativeOutput wrapper."""
        config = ModelConfig(provider="openai", model="gpt-4o")
        result = get_output_type(config, _TestModel)
        assert isinstance(result, NativeOutput)

    def test_azure_wraps_with_native_output(self) -> None:
        """Azure returns NativeOutput wrapper."""
        config = ModelConfig(provider="azure", model="gpt-4o")
        result = get_output_type(config, _TestModel)
        assert isinstance(result, NativeOutput)

    def test_anthropic_wraps_with_native_output(self) -> None:
        """Anthropic returns NativeOutput wrapper."""
        config = ModelConfig(provider="anthropic", model="claude-3-5-sonnet-20241022")
        result = get_output_type(config, _TestModel)
        assert isinstance(result, NativeOutput)

    def test_nvidia_openai_wraps_with_native_output(self) -> None:
        """NVIDIA with openai/* prefix returns NativeOutput wrapper."""
        config = ModelConfig(provider="nvidia", model="openai/gpt-4o-mini")
        result = get_output_type(config, _TestModel)
        assert isinstance(result, NativeOutput)

    def test_google_gla_returns_raw_type(self) -> None:
        """Google GLA returns raw type without wrapper."""
        config = ModelConfig(provider="google-gla", model="gemini-2.0-flash")
        result = get_output_type(config, _TestModel)
        assert result is _TestModel

    def test_mistral_returns_raw_type(self) -> None:
        """Mistral returns raw type without wrapper."""
        config = ModelConfig(provider="mistral", model="mistral-large-latest")
        result = get_output_type(config, _TestModel)
        assert result is _TestModel

    def test_nvidia_non_openai_returns_raw_type(self) -> None:
        """NVIDIA with non-openai models returns raw type."""
        config = ModelConfig(provider="nvidia", model="meta/llama-3.1-70b-instruct")
        result = get_output_type(config, _TestModel)
        assert result is _TestModel

    def test_openrouter_google_route_wraps_with_native_output(self) -> None:
        """OpenRouter google/* route returns NativeOutput wrapper."""
        config = ModelConfig(provider="openrouter", model="google/gemini-2.5-flash")
        result = get_output_type(config, _TestModel)
        assert isinstance(result, NativeOutput)

    def test_openrouter_deepseek_route_returns_raw_type(self) -> None:
        """OpenRouter deepseek/* route returns raw type."""
        config = ModelConfig(provider="openrouter", model="deepseek/deepseek-chat")
        result = get_output_type(config, _TestModel)
        assert result is _TestModel


# ---------------------------------------------------------------------------
# create_model_settings unit tests
# ---------------------------------------------------------------------------


class TestCreateModelSettings:
    """Unit tests for create_model_settings function (AC: 3)."""

    def test_native_provider_no_parallel_tool_calls_override(self) -> None:
        """Native providers don't get parallel_tool_calls disabled."""
        config = ModelConfig(provider="openai", model="gpt-4o", temperature=0.7)
        settings = create_model_settings(config)
        assert settings is not None
        assert settings.get("temperature") == 0.7
        assert "parallel_tool_calls" not in settings

    def test_non_native_provider_disables_parallel_tool_calls(self) -> None:
        """Non-native providers get parallel_tool_calls=False."""
        config = ModelConfig(provider="google-gla", model="gemini-2.0-flash", temperature=0.5)
        settings = create_model_settings(config)
        assert settings is not None
        assert settings["parallel_tool_calls"] is False
        assert settings["temperature"] == 0.5

    def test_mistral_disables_parallel_tool_calls(self) -> None:
        """Mistral gets parallel_tool_calls=False."""
        config = ModelConfig(provider="mistral", model="mistral-large-latest")
        settings = create_model_settings(config)
        assert settings is not None
        assert settings["parallel_tool_calls"] is False

    def test_nvidia_non_openai_disables_parallel_tool_calls(self) -> None:
        """NVIDIA non-openai models get parallel_tool_calls=False."""
        config = ModelConfig(
            provider="nvidia", model="meta/llama-3.1-70b-instruct", max_tokens=1000
        )
        settings = create_model_settings(config)
        assert settings is not None
        assert settings["parallel_tool_calls"] is False
        assert settings["max_tokens"] == 1000

    def test_openrouter_deepseek_route_disables_parallel_tool_calls(self) -> None:
        """OpenRouter deepseek/* route gets parallel_tool_calls=False."""
        config = ModelConfig(provider="openrouter", model="deepseek/deepseek-chat", max_tokens=1000)
        settings = create_model_settings(config)
        assert settings is not None
        assert settings["parallel_tool_calls"] is False
        assert settings["max_tokens"] == 1000

    def test_openrouter_openai_route_no_parallel_tool_calls_override(self) -> None:
        """OpenRouter openai/* route keeps parallel tool calls enabled."""
        config = ModelConfig(provider="openrouter", model="openai/gpt-4o", max_tokens=1000)
        settings = create_model_settings(config)
        assert settings is not None
        assert "parallel_tool_calls" not in settings
        assert settings["max_tokens"] == 1000

    def test_preserves_temperature(self) -> None:
        """Settings preserve temperature from config."""
        config = ModelConfig(provider="google-gla", model="gemini-2.0-flash", temperature=0.9)
        settings = create_model_settings(config)
        assert settings is not None
        assert settings["temperature"] == 0.9

    def test_preserves_max_tokens(self) -> None:
        """Settings preserve max_tokens from config."""
        config = ModelConfig(provider="mistral", model="mistral-large-latest", max_tokens=2048)
        settings = create_model_settings(config)
        assert settings is not None
        assert settings["max_tokens"] == 2048

    def test_preserves_seed(self) -> None:
        """Settings preserve seed from config."""
        config = ModelConfig(provider="google-gla", model="gemini-2.0-flash", seed=42)
        settings = create_model_settings(config)
        assert settings is not None
        assert settings["seed"] == 42

    def test_all_params_none_returns_none(self) -> None:
        """Returns None when no parameters are set for native provider."""
        config = ModelConfig(provider="openai", model="gpt-4o")
        settings = create_model_settings(config)
        assert settings is None

    def test_all_params_none_non_native_returns_settings_with_parallel_false(self) -> None:
        """Returns settings with parallel_tool_calls=False for non-native even with no other params."""
        config = ModelConfig(provider="google-gla", model="gemini-2.0-flash")
        settings = create_model_settings(config)
        assert settings is not None
        assert settings["parallel_tool_calls"] is False


# ---------------------------------------------------------------------------
# _is_retryable_http_error unit tests
# ---------------------------------------------------------------------------


class TestIsRetryableHttpError:
    """Unit tests for the _is_retryable_http_error predicate."""

    def test_429_is_retryable(self) -> None:
        assert _is_retryable_http_error(_make_status_error(429)) is True

    def test_500_is_retryable(self) -> None:
        assert _is_retryable_http_error(_make_status_error(500)) is True

    def test_502_is_retryable(self) -> None:
        assert _is_retryable_http_error(_make_status_error(502)) is True

    def test_503_is_retryable(self) -> None:
        assert _is_retryable_http_error(_make_status_error(503)) is True

    def test_504_is_retryable(self) -> None:
        assert _is_retryable_http_error(_make_status_error(504)) is True

    def test_400_not_retryable(self) -> None:
        assert _is_retryable_http_error(_make_status_error(400)) is False

    def test_401_not_retryable(self) -> None:
        assert _is_retryable_http_error(_make_status_error(401)) is False

    def test_403_not_retryable(self) -> None:
        assert _is_retryable_http_error(_make_status_error(403)) is False

    def test_404_not_retryable(self) -> None:
        assert _is_retryable_http_error(_make_status_error(404)) is False

    def test_non_http_error_not_retryable(self) -> None:
        assert _is_retryable_http_error(ValueError("boom")) is False

    def test_connect_error_is_retryable(self) -> None:
        assert _is_retryable_http_error(httpx2.ConnectError("refused")) is True

    def test_remote_protocol_error_is_retryable(self) -> None:
        assert _is_retryable_http_error(httpx2.RemoteProtocolError("peer closed")) is True

    def test_read_error_is_retryable(self) -> None:
        assert _is_retryable_http_error(httpx2.ReadError("read failed")) is True

    def test_write_error_is_retryable(self) -> None:
        assert _is_retryable_http_error(httpx2.WriteError("write failed")) is True

    def test_timeout_not_retryable(self) -> None:
        assert _is_retryable_http_error(httpx2.TimeoutException("timeout")) is False

    def test_insufficient_quota_429_not_retryable(self) -> None:
        """A billing failure is not a rate limit: retrying it only delays the same answer."""
        body = (
            b'{"error": {"message": "You have no credits remaining", "type": "insufficient_quota"}}'
        )
        assert _is_retryable_http_error(_make_status_error(429, body=body)) is False

    @pytest.mark.parametrize(
        "body",
        [
            b'{"error": {"message": "Rate limit reached", "type": "rate_limit_exceeded"}}',
            b"",
            b"<html>Too Many Requests</html>",
            b"[]",
            b'{"error": "a string"}',
            b'{"error": {"type": null}}',
        ],
        ids=["rate-limit", "empty", "non-json", "json-array", "error-string", "type-null"],
    )
    def test_any_other_429_body_stays_retryable(self, body: bytes) -> None:
        assert _is_retryable_http_error(_make_status_error(429, body=body)) is True

    def test_a_429_never_read_stays_retryable(self) -> None:
        """The predicate runs inside tenacity, so an unread body must not make it raise."""
        request = httpx2.Request("GET", "https://api.example.com/test")
        response = httpx2.Response(429, stream=httpx2.AsyncByteStream(), request=request)
        exc = httpx2.HTTPStatusError("HTTP 429", request=request, response=response)
        assert _is_retryable_http_error(exc) is True

    def test_insufficient_quota_on_a_5xx_stays_retryable(self) -> None:
        """Only a 429 fails fast on the quota body; a server error is retried whatever it says."""
        body = b'{"error": {"type": "insufficient_quota"}}'
        assert _is_retryable_http_error(_make_status_error(503, body=body)) is True


class TestRaiseForRetryableStatus:
    """The transport's validator raises exactly what the retry policy retries."""

    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_a_retryable_status_is_raised(self, status: int) -> None:
        request = httpx2.Request("POST", "https://api.example.com/test")
        with pytest.raises(httpx2.HTTPStatusError):
            _raise_for_retryable_status(httpx2.Response(status, request=request))

    @pytest.mark.parametrize("status", [200, 201, 400, 401, 403, 404, 409, 422])
    def test_any_other_status_is_left_to_the_caller(self, status: int) -> None:
        request = httpx2.Request("POST", "https://api.example.com/test")
        _raise_for_retryable_status(httpx2.Response(status, request=request))

    @pytest.mark.parametrize("status", [400, 401, 404, 429, 500, 503, 599, 600])
    def test_it_agrees_with_the_retry_predicate(self, status: int) -> None:
        """One definition of retryable: the validator and the predicate never drift."""
        assert _is_retryable_status(status) is _is_retryable_http_error(_make_status_error(status))


# ---------------------------------------------------------------------------
# create_http_client tests
# ---------------------------------------------------------------------------


class TestCreateHttpClient:
    """Tests for create_http_client factory function."""

    def test_returns_async_client(self) -> None:
        """create_http_client returns an httpx2.AsyncClient."""
        client = create_http_client()
        assert isinstance(client, httpx2.AsyncClient)

    def test_transport_is_httpx2_tenacity_transport(self) -> None:
        """Client uses pydantic-ai's AsyncHTTPX2TenacityTransport, not the deprecated one.

        The name matters: ``AsyncTenacityTransport`` still exists upstream and still
        imports cleanly, so the wrong one type-checks here and fails at runtime. It sits
        between the transport that returns the final status and the body buffer.
        """
        client = create_http_client()
        assert isinstance(client._transport, providers._ReturnFinalStatus)
        retrying = client._transport.wrapped
        assert isinstance(retrying, AsyncHTTPX2TenacityTransport)
        assert isinstance(retrying.wrapped, providers._BufferErrorBody)

    def test_custom_timeout(self) -> None:
        """Client timeout reflects timeout_s parameter."""
        client = create_http_client(timeout_s=45.0)
        assert client._timeout.read == 45.0

    def test_default_timeout(self) -> None:
        """Client uses 120s default timeout."""
        client = create_http_client()
        assert client._timeout.read == 120.0

    @pytest.mark.asyncio
    async def test_client_usable_as_context_manager(self) -> None:
        """Client works as an async context manager."""
        async with create_http_client() as client:
            assert isinstance(client, httpx2.AsyncClient)

    @pytest.mark.asyncio
    async def test_retry_on_429_then_success(self) -> None:
        """Client retries on 429, succeeds on third attempt."""
        request = httpx2.Request("GET", "https://api.example.com/test")
        responses = [
            httpx2.Response(429, request=request),
            httpx2.Response(429, request=request),
            httpx2.Response(200, request=request),
        ]
        call_count = 0

        async def fake_handle(req: httpx2.Request) -> httpx2.Response:
            nonlocal call_count
            resp = responses[call_count]
            call_count += 1
            return resp

        client = create_http_client(max_attempts=5, exp_multiplier=0.01, exp_max_s=0.05)
        with patch.object(_base_transport(client), "handle_async_request", side_effect=fake_handle):
            response = await client.get("https://api.example.com/test")

        assert response.status_code == 200
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_retry_on_500_then_success(self) -> None:
        """Client retries on 500, succeeds on second attempt."""
        request = httpx2.Request("GET", "https://api.example.com/test")
        responses = [
            httpx2.Response(500, request=request),
            httpx2.Response(200, request=request),
        ]
        call_count = 0

        async def fake_handle(req: httpx2.Request) -> httpx2.Response:
            nonlocal call_count
            resp = responses[call_count]
            call_count += 1
            return resp

        client = create_http_client(max_attempts=3, exp_multiplier=0.01, exp_max_s=0.05)
        with patch.object(_base_transport(client), "handle_async_request", side_effect=fake_handle):
            response = await client.get("https://api.example.com/test")

        assert response.status_code == 200
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_max_retries_enforced(self) -> None:
        """After max_attempts, the last 5xx is returned with its body, not raised.

        A deliberate change of contract: an exhausted 429/5xx used to escape as a
        bodiless ``httpx2.HTTPStatusError``. It is now a response, as a non-retryable
        4xx already was, so a provider SDK can read it and raise its typed error.

        The body is sent unread (``stream=``): a ``json=`` response reads itself in
        its constructor, so it would stay readable even with the body buffer gone.
        """
        call_count = 0

        async def always_500(req: httpx2.Request) -> httpx2.Response:
            nonlocal call_count
            call_count += 1
            body = httpx2.ByteStream(b'{"error": {"message": "down"}}')
            return httpx2.Response(500, stream=body, request=req)

        client = create_http_client(max_attempts=3, exp_multiplier=0.01, exp_max_s=0.05)
        with patch.object(_base_transport(client), "handle_async_request", side_effect=always_500):
            response = await client.get("https://api.example.com/test")

        assert response.status_code == 500
        assert response.json() == {"error": {"message": "down"}}
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_no_retry_on_400_and_the_body_is_readable(self) -> None:
        """A 400 is returned once, not retried and not raised, with its body readable.

        Raising it in the transport would close the response unread, and the SDK
        would report a bodiless error as a connection error.
        """
        call_count = 0

        async def always_400(req: httpx2.Request) -> httpx2.Response:
            nonlocal call_count
            call_count += 1
            return httpx2.Response(400, json={"error": {"code": "bad"}}, request=req)

        client = create_http_client(max_attempts=5, exp_multiplier=0.01, exp_max_s=0.05)
        with patch.object(_base_transport(client), "handle_async_request", side_effect=always_400):
            response = await client.get("https://api.example.com/test")

        assert response.status_code == 400
        assert response.json() == {"error": {"code": "bad"}}
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_no_retry_on_404(self) -> None:
        """A 404 is returned once, not retried and not raised."""
        call_count = 0

        async def always_404(req: httpx2.Request) -> httpx2.Response:
            nonlocal call_count
            call_count += 1
            return httpx2.Response(404, request=req)

        client = create_http_client(max_attempts=5, exp_multiplier=0.01, exp_max_s=0.05)
        with patch.object(_base_transport(client), "handle_async_request", side_effect=always_404):
            response = await client.get("https://api.example.com/test")

        assert response.status_code == 404
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_a_content_filter_400_reaches_the_sdk_with_its_body(self) -> None:
        """An Azure content-filter refusal arrives as the SDK's typed error, readable.

        Before, the transport raised the 400 unread, and the OpenAI SDK reported a
        connection error with no code and no categories.
        """
        import openai

        body = {
            "error": {
                "code": "content_filter",
                "message": "The response was filtered.",
                "innererror": {
                    "code": "ResponsibleAIPolicyViolation",
                    "content_filter_result": {"jailbreak": {"detected": True, "filtered": True}},
                },
            }
        }

        async def refuse(req: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(400, json=body, request=req)

        client = create_http_client(max_attempts=5, exp_multiplier=0.01, exp_max_s=0.05)
        sdk = openai.AsyncOpenAI(
            api_key="test", base_url="https://api.example.com/v1", http_client=client, max_retries=0
        )
        with patch.object(_base_transport(client), "handle_async_request", side_effect=refuse):
            with pytest.raises(openai.BadRequestError) as caught:
                await sdk.responses.create(model="gpt-test", input="hi")

        assert caught.value.status_code == 400
        assert caught.value.code == "content_filter"

    @pytest.mark.asyncio
    async def test_success_without_retry(self) -> None:
        """Client returns 200 immediately with no retries."""
        call_count = 0

        async def success(req: httpx2.Request) -> httpx2.Response:
            nonlocal call_count
            call_count += 1
            return httpx2.Response(200, request=req)

        client = create_http_client(max_attempts=5)
        with patch.object(_base_transport(client), "handle_async_request", side_effect=success):
            response = await client.get("https://api.example.com/test")

        assert response.status_code == 200
        assert call_count == 1


# ---------------------------------------------------------------------------
# create_model factory tests
# ---------------------------------------------------------------------------


class TestCreateModel:
    """Unit tests for the create_model factory function."""

    # ------------------------------------------------------------------
    # OpenAI
    # ------------------------------------------------------------------

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_create_openai_model(self, mock_model_cls, mock_provider_cls) -> None:
        """create_model returns an OpenAIResponsesModel for provider='openai'."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai", model="gpt-5.6-luna", temperature=0.7, max_tokens=1000)

        result = create_model(config, http_client=mock_client)

        mock_model_cls.assert_called_once()
        call_kwargs = mock_model_cls.call_args.kwargs
        assert call_kwargs["model_name"] == "gpt-5.6-luna"
        assert result is mock_model_cls.return_value

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_openai_model_settings_temperature(self, mock_model_cls, mock_provider_cls) -> None:
        """Temperature is passed via OpenAIResponsesModelSettings for OpenAI."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai", model="gpt-5.6-luna", temperature=0.5)

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings is not None
        assert settings["temperature"] == 0.5

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_openai_reasoning_effort(self, mock_model_cls, mock_provider_cls) -> None:
        """reasoning_effort maps to openai_reasoning_effort in settings."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai", model="gpt-5.6-sol", reasoning_effort="high")

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings is not None
        assert settings["openai_reasoning_effort"] == "high"

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_openai_seed_passed_in_settings(self, mock_model_cls, mock_provider_cls) -> None:
        """seed is included in OpenAIChatModelSettings when set."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai", model="gpt-5.6-luna", seed=42)

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings is not None
        assert settings["seed"] == 42

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_openai_http_client_passed_to_provider(self, mock_model_cls, mock_provider_cls) -> None:
        """http_client is passed to OpenAIProvider."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai", model="gpt-5.6-luna")

        create_model(config, http_client=mock_client)

        mock_provider_cls.assert_called_once_with(http_client=mock_client)

    # ------------------------------------------------------------------
    # OpenAI Chat
    # ------------------------------------------------------------------

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_create_openai_chat_model(self, mock_model_cls, mock_provider_cls) -> None:
        """create_model returns an OpenAIChatModel for provider='openai'."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai-chat", model="gpt-4o", temperature=0.7, max_tokens=1000)

        result = create_model(config, http_client=mock_client)

        mock_model_cls.assert_called_once()
        call_kwargs = mock_model_cls.call_args.kwargs
        assert call_kwargs["model_name"] == "gpt-4o"
        assert result is mock_model_cls.return_value

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_openai_chat_model_settings_temperature(self, mock_model_cls, mock_provider_cls) -> None:
        """Temperature is passed via OpenAIChatModelSettings for OpenAI."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai-chat", model="gpt-4o", temperature=0.5)

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings is not None
        assert settings["temperature"] == 0.5

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_openai_chat_reasoning_effort(self, mock_model_cls, mock_provider_cls) -> None:
        """reasoning_effort maps to openai_reasoning_effort in settings."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai-chat", model="o1", reasoning_effort="high")

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings is not None
        assert settings["openai_reasoning_effort"] == "high"

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_openai_chat_seed_passed_in_settings(self, mock_model_cls, mock_provider_cls) -> None:
        """seed is included in OpenAIChatModelSettings when set."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai-chat", model="gpt-4o", seed=42)

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings is not None
        assert settings["seed"] == 42

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_openai_chat_http_client_passed_to_provider(self, mock_model_cls, mock_provider_cls) -> None:
        """http_client is passed to OpenAIProvider."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai-chat", model="gpt-4o")

        create_model(config, http_client=mock_client)

        mock_provider_cls.assert_called_once_with(http_client=mock_client)

    # ------------------------------------------------------------------
    # Azure
    # ------------------------------------------------------------------

    @patch.dict("os.environ", {"AZURE_OPENAI_ENDPOINT": "https://my-azure.openai.azure.com"})
    @patch("pydantic_ai.providers.azure.AzureProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_create_azure_model(self, mock_model_cls, mock_provider_cls) -> None:
        """create_model returns an OpenAIResponsesModel for provider='azure'."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="azure", model="gpt-4o")

        result = create_model(config, http_client=mock_client)

        mock_model_cls.assert_called_once()
        assert mock_model_cls.call_args.kwargs["model_name"] == "gpt-4o"
        assert result is mock_model_cls.return_value

    @patch.dict("os.environ", {"AZURE_OPENAI_ENDPOINT": "https://my-azure.openai.azure.com"})
    @patch("pydantic_ai.providers.azure.AzureProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_azure_uses_endpoint_from_env(self, mock_model_cls, mock_provider_cls) -> None:
        """Azure provider uses AZURE_OPENAI_ENDPOINT environment variable."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="azure", model="gpt-4o")

        create_model(config, http_client=mock_client)

        mock_provider_cls.assert_called_once_with(
            azure_endpoint="https://my-azure.openai.azure.com",
            http_client=mock_client,
        )

    @patch.dict("os.environ", {}, clear=False)
    def test_azure_raises_when_endpoint_unset(self) -> None:
        """Azure provider raises ValueError when AZURE_OPENAI_ENDPOINT is not set."""
        import os

        os.environ.pop("AZURE_OPENAI_ENDPOINT", None)
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="azure", model="gpt-4o")

        with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT"):
            create_model(config, http_client=mock_client)

    # ------------------------------------------------------------------
    # Azure Chat
    # ------------------------------------------------------------------

    @patch.dict("os.environ", {"AZURE_OPENAI_ENDPOINT": "https://my-azure.openai.azure.com"})
    @patch("pydantic_ai.providers.azure.AzureProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_create_azure_chat_model(self, mock_model_cls, mock_provider_cls) -> None:
        """create_model returns an OpenAIChatModel for provider='azure-chat'."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="azure-chat", model="gpt-4o")

        result = create_model(config, http_client=mock_client)

        mock_model_cls.assert_called_once()
        assert mock_model_cls.call_args.kwargs["model_name"] == "gpt-4o"
        assert result is mock_model_cls.return_value

    @patch.dict("os.environ", {"AZURE_OPENAI_ENDPOINT": "https://my-azure.openai.azure.com"})
    @patch("pydantic_ai.providers.azure.AzureProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_azure_chat_uses_endpoint_from_env(self, mock_model_cls, mock_provider_cls) -> None:
        """Azure chat provider uses AZURE_OPENAI_ENDPOINT environment variable."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="azure-chat", model="gpt-4o")

        create_model(config, http_client=mock_client)

        mock_provider_cls.assert_called_once_with(
            azure_endpoint="https://my-azure.openai.azure.com",
            http_client=mock_client,
        )

    @patch.dict("os.environ", {}, clear=False)
    def test_azure_chat_raises_when_endpoint_unset(self) -> None:
        """Azure chat provider raises ValueError when AZURE_OPENAI_ENDPOINT is not set."""
        import os

        os.environ.pop("AZURE_OPENAI_ENDPOINT", None)
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="azure-chat", model="gpt-4o")

        with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT"):
            create_model(config, http_client=mock_client)

    # ------------------------------------------------------------------
    # Anthropic
    # ------------------------------------------------------------------

    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    def test_create_anthropic_model(self, mock_model_cls, mock_provider_cls) -> None:
        """create_model returns an AnthropicModel for provider='anthropic'."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(
            provider="anthropic",
            model="claude-3-5-sonnet-20241022",
            temperature=0.5,
        )

        result = create_model(config, http_client=mock_client)

        mock_model_cls.assert_called_once()
        assert mock_model_cls.call_args.kwargs["model_name"] == "claude-3-5-sonnet-20241022"
        assert result is mock_model_cls.return_value

    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    def test_anthropic_http_client_passed_to_provider(
        self, mock_model_cls, mock_provider_cls
    ) -> None:
        """http_client is passed to AnthropicProvider."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="anthropic", model="claude-3-5-sonnet-20241022")

        create_model(config, http_client=mock_client)

        mock_provider_cls.assert_called_once_with(http_client=mock_client)

    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    def test_anthropic_reasoning_effort(self, mock_model_cls, mock_provider_cls) -> None:
        """reasoning_effort maps to anthropic_effort alongside the core settings."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(
            provider="anthropic", model="claude-opus-5-5", max_tokens=1000, reasoning_effort="max"
        )

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings == {"max_tokens": 1000, "anthropic_effort": "max"}

    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    def test_anthropic_no_params_produce_no_settings(
        self, mock_model_cls, mock_provider_cls
    ) -> None:
        """With no core setting and no effort, settings=None is passed, not an empty dict."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="anthropic", model="claude-opus-5-5")

        create_model(config, http_client=mock_client)

        assert mock_model_cls.call_args.kwargs["settings"] is None

    async def test_anthropic_reasoning_effort_reaches_request_body(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The effort is sent as the request's output_config.effort."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        bodies: list[dict[str, object]] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            bodies.append(json.loads(request.content))
            return httpx2.Response(200, json=_anthropic_message_body())

        config = ModelConfig(
            provider="anthropic", model="claude-opus-5-5", max_tokens=64, reasoning_effort="xhigh"
        )
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))

        await Agent(create_model(config, http_client=http_client)).run("hi")

        assert bodies[0]["output_config"] == {"effort": "xhigh"}

    @pytest.mark.parametrize(
        ("gemini_id", "effort", "expected_thinking"),
        [
            ("gemini-2.5-flash", "low", {"thinking_budget": 2048, "include_thoughts": True}),
            ("gemini-3.5-flash", "medium", {"thinking_level": "MEDIUM", "include_thoughts": True}),
            ("gemini-4-hydrogen", "low", {"thinking_level": "LOW"}),
            ("gemini-4-neon", "xhigh", {"thinking_level": "XHIGH"}),
            ("gemini-2.0-flash", "low", None),
            ("gemini-4-carbon", None, None),
        ],
    )
    async def test_vertex_providers_share_adc_and_route_to_their_own_endpoints(
        self,
        monkeypatch: pytest.MonkeyPatch,
        gemini_id: str,
        effort: Literal["low", "medium", "xhigh"] | None,
        expected_thinking: dict[str, str | int | bool] | None,
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "vertex-test")
        monkeypatch.setenv("CLOUD_ML_REGION", "europe-west1")
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "vertex-test")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
        monkeypatch.setenv("GOOGLE_API_KEY", "developer-api-key")
        monkeypatch.delenv("ANTHROPIC_VERTEX_BASE_URL", raising=False)
        monkeypatch.delenv("GOOGLE_VERTEX_BASE_URL", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        model_id = "claude-sonnet-4-6"
        credentials = MagicMock(token="test-access-token", expired=False, quota_project_id=None)
        config = ModelConfig(
            provider="anthropic-vertex", model=model_id, max_tokens=64, reasoning_effort="high"
        )
        gemini_config = ModelConfig(
            provider="google-vertex", model=gemini_id, max_tokens=64, reasoning_effort=effort
        )

        def handler(request: httpx2.Request) -> httpx2.Response:
            assert request.method == "POST"
            assert request.headers["Authorization"] == "Bearer test-access-token"
            assert "x-api-key" not in request.headers
            assert "x-goog-api-key" not in request.headers
            assert "key" not in request.url.params
            body = json.loads(request.content)
            if request.url.path.endswith(":generateContent"):
                assert request.url.host == "aiplatform.googleapis.com"
                assert request.url.path.endswith(
                    "/projects/vertex-test/locations/global/publishers/google/"
                    f"models/{gemini_id}:generateContent"
                )
                assert body["generationConfig"]["maxOutputTokens"] == 64
                assert body["generationConfig"].get("thinkingConfig") == expected_thinking
                return httpx2.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "content": {"role": "model", "parts": [{"text": "Gemini OK"}]},
                                "finishReason": "STOP",
                            }
                        ],
                    },
                )
            assert str(request.url) == (
                "https://europe-west1-aiplatform.googleapis.com/v1/projects/vertex-test/"
                f"locations/europe-west1/publishers/anthropic/models/{model_id}:rawPredict"
            )
            assert body["max_tokens"] == 64
            assert body["output_config"] == {"effort": "high"}
            return httpx2.Response(200, json={**_anthropic_message_body(), "model": model_id})

        with patch("google.auth.default", return_value=(credentials, "adc-project")) as adc:
            async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
                claude = Agent(create_model(config, http_client=client))
                gemini = Agent(create_model(gemini_config, http_client=client))
                claude_result = await claude.run("hi")
                gemini_result = await gemini.run("hi")

        assert adc.call_count == 2
        assert claude_result.output == "ok"
        assert gemini_result.output == "Gemini OK"
        assert get_output_type(config, _TestModel) is _TestModel
        assert get_output_type(gemini_config, _TestModel) is _TestModel

    @pytest.mark.parametrize("missing", ["ANTHROPIC_VERTEX_PROJECT_ID", "CLOUD_ML_REGION"])
    def test_anthropic_vertex_requires_explicit_project_and_region(
        self, monkeypatch: pytest.MonkeyPatch, missing: str
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "vertex-test")
        monkeypatch.setenv("CLOUD_ML_REGION", "europe-west1")
        monkeypatch.setenv(missing, " ")
        config = ModelConfig(provider="anthropic-vertex", model="claude-sonnet-4-5@20250929")

        with pytest.raises(ValueError, match=missing):
            create_model(config, http_client=MagicMock(spec=httpx2.AsyncClient))

    # ------------------------------------------------------------------
    # Google
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("provider", ["google-gla", "google-vertex"])
    def test_google_rejects_max_effort(
        self, monkeypatch: pytest.MonkeyPatch, provider: Literal["google-gla", "google-vertex"]
    ) -> None:
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "vertex-test")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
        config = ModelConfig(provider=provider, model="gemini-4-hydrogen", reasoning_effort="max")

        with pytest.raises(ValueError, match="Gemini does not support max reasoning_effort"):
            create_model(config, http_client=MagicMock(spec=httpx2.AsyncClient))

    @pytest.mark.parametrize("missing", ["GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION"])
    def test_google_vertex_requires_explicit_project_and_location(
        self, monkeypatch: pytest.MonkeyPatch, missing: str
    ) -> None:
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "vertex-test")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
        monkeypatch.setenv(missing, " ")
        config = ModelConfig(provider="google-vertex", model="gemini-2.5-flash")

        with pytest.raises(ValueError, match=missing):
            create_model(config, http_client=MagicMock(spec=httpx2.AsyncClient))

    def test_create_google_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """create_model returns a GoogleModel for provider='google-gla'."""
        import sys

        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        mock_google_model = MagicMock()
        mock_google_provider = MagicMock()
        mock_models_google = MagicMock(GoogleModel=mock_google_model)
        mock_providers_google = MagicMock(GoogleProvider=mock_google_provider)

        with patch.dict(
            sys.modules,
            {
                "pydantic_ai.models.google": mock_models_google,
                "pydantic_ai.providers.google": mock_providers_google,
            },
        ):
            mock_client = MagicMock(spec=httpx2.AsyncClient)
            config = ModelConfig(
                provider="google-gla", model="gemini-3.5-flash", reasoning_effort="medium"
            )

            result = create_model(config, http_client=mock_client)

        mock_google_model.assert_called_once()
        assert mock_google_model.call_args.kwargs["model_name"] == "gemini-3.5-flash"
        assert mock_google_model.call_args.kwargs["settings"] == {"thinking": "medium"}
        assert result is mock_google_model.return_value

    def test_google_http_client_passed_to_provider(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """http_client and the resolved api_key are passed to GoogleProvider."""
        import sys

        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        mock_google_model = MagicMock()
        mock_google_provider = MagicMock()
        mock_models_google = MagicMock(GoogleModel=mock_google_model)
        mock_providers_google = MagicMock(GoogleProvider=mock_google_provider)

        with patch.dict(
            sys.modules,
            {
                "pydantic_ai.models.google": mock_models_google,
                "pydantic_ai.providers.google": mock_providers_google,
            },
        ):
            mock_client = MagicMock(spec=httpx2.AsyncClient)
            config = ModelConfig(provider="google-gla", model="gemini-2.0-flash")

            create_model(config, http_client=mock_client)

        mock_google_provider.assert_called_once_with(api_key="test-key", http_client=mock_client)

    def test_create_google_model_missing_credentials_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """create_model raises ValueError when neither Google env var is set."""
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="google-gla", model="gemini-2.0-flash")

        with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
            create_model(config, http_client=mock_client)

    # ------------------------------------------------------------------
    # Mistral
    # ------------------------------------------------------------------

    @patch("pydantic_ai.providers.mistral.MistralProvider")
    @patch("pydantic_ai.models.mistral.MistralModel")
    def test_create_mistral_model(self, mock_model_cls, mock_provider_cls) -> None:
        """create_model returns a MistralModel for provider='mistral'."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="mistral", model="mistral-large-latest")

        result = create_model(config, http_client=mock_client)

        mock_model_cls.assert_called_once()
        assert mock_model_cls.call_args.kwargs["model_name"] == "mistral-large-latest"
        assert result is mock_model_cls.return_value

    @patch("pydantic_ai.providers.mistral.MistralProvider")
    @patch("pydantic_ai.models.mistral.MistralModel")
    def test_mistral_http_client_passed_to_provider(
        self, mock_model_cls, mock_provider_cls
    ) -> None:
        """http_client is passed to MistralProvider."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="mistral", model="mistral-large-latest")

        create_model(config, http_client=mock_client)

        mock_provider_cls.assert_called_once_with(http_client=mock_client)

    # ------------------------------------------------------------------
    # NVIDIA
    # ------------------------------------------------------------------

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_create_nvidia_model(self, mock_model_cls, mock_provider_cls) -> None:
        """create_model returns an OpenAIChatModel for provider='nvidia'."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="nvidia", model="meta/llama-3.1-70b-instruct")

        result = create_model(config, http_client=mock_client)

        mock_model_cls.assert_called_once()
        assert mock_model_cls.call_args.kwargs["model_name"] == "meta/llama-3.1-70b-instruct"
        assert result is mock_model_cls.return_value

    @patch.dict("os.environ", {"NVIDIA_BASE_URL": "https://custom.nvidia.com/v1"})
    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_nvidia_uses_base_url_from_env(self, mock_model_cls, mock_provider_cls) -> None:
        """NVIDIA provider uses NVIDIA_BASE_URL environment variable."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="nvidia", model="meta/llama-3.1-70b-instruct")

        create_model(config, http_client=mock_client)

        mock_provider_cls.assert_called_once_with(
            base_url="https://custom.nvidia.com/v1",
            http_client=mock_client,
        )

    @patch.dict("os.environ", {}, clear=False)
    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIChatModel")
    def test_nvidia_default_base_url(self, mock_model_cls, mock_provider_cls) -> None:
        """NVIDIA provider defaults to integrate.api.nvidia.com when env var unset."""
        import os

        os.environ.pop("NVIDIA_BASE_URL", None)
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="nvidia", model="meta/llama-3.1-70b-instruct")

        create_model(config, http_client=mock_client)

        call_kwargs = mock_provider_cls.call_args.kwargs
        assert call_kwargs["base_url"] == "https://integrate.api.nvidia.com/v1"

    # ------------------------------------------------------------------
    # OpenRouter
    # ------------------------------------------------------------------

    @patch("pydantic_ai.providers.openrouter.OpenRouterProvider")
    @patch("pydantic_ai.models.openrouter.OpenRouterModel")
    def test_create_openrouter_model(self, mock_model_cls, mock_provider_cls) -> None:
        """create_model returns an OpenRouterModel for provider='openrouter'."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openrouter", model="deepseek/deepseek-v4-flash-0731")

        result = create_model(config, http_client=mock_client)

        mock_model_cls.assert_called_once()
        assert mock_model_cls.call_args.kwargs["model_name"] == "deepseek/deepseek-v4-flash-0731"
        assert result is mock_model_cls.return_value

    @patch("pydantic_ai.providers.openrouter.OpenRouterProvider")
    @patch("pydantic_ai.models.openrouter.OpenRouterModel")
    def test_openrouter_http_client_passed_to_provider(
        self, mock_model_cls, mock_provider_cls
    ) -> None:
        """The shared http client reaches OpenRouterProvider and the provider reaches the model."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openrouter", model="deepseek/deepseek-chat")

        create_model(config, http_client=mock_client)

        assert mock_provider_cls.call_args.kwargs["http_client"] is mock_client
        assert mock_model_cls.call_args.kwargs["provider"] is mock_provider_cls.return_value

    @patch("pydantic_ai.providers.openrouter.OpenRouterProvider")
    @patch("pydantic_ai.models.openrouter.OpenRouterModel")
    def test_openrouter_settings_pass_through(self, mock_model_cls, mock_provider_cls) -> None:
        """Core settings reach the model as plain ModelSettings."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(
            provider="openrouter",
            model="deepseek/deepseek-chat",
            temperature=0.2,
            max_tokens=500,
            seed=7,
        )

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings == {"temperature": 0.2, "max_tokens": 500, "seed": 7}

    @patch("pydantic_ai.providers.openrouter.OpenRouterProvider")
    @patch("pydantic_ai.models.openrouter.OpenRouterModel")
    def test_openrouter_reasoning_effort_mapped(self, mock_model_cls, mock_provider_cls) -> None:
        """reasoning_effort maps to openrouter_reasoning, max included."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(
            provider="openrouter", model="openai/gpt-6-luna", reasoning_effort="max"
        )

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings == {"openrouter_reasoning": {"effort": "max"}}

    async def test_openrouter_reasoning_effort_reaches_request_body(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The effort is sent as the request's reasoning object, alongside routing."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        bodies: list[dict[str, object]] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            bodies.append(json.loads(request.content))
            return httpx2.Response(200, json=_chat_completion_body())

        config = ModelConfig(
            provider="openrouter",
            model="openai/gpt-6-luna",
            reasoning_effort="xhigh",
            openrouter_provider=OpenRouterRouting(only=["openai"]),
        )
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))

        await Agent(create_model(config, http_client=http_client)).run("hi")

        assert bodies[0]["reasoning"] == {"effort": "xhigh"}
        assert bodies[0]["provider"] == {"only": ["openai"]}

    @patch.dict("os.environ", {}, clear=False)
    def test_openrouter_missing_api_key_raises(self) -> None:
        """Without OPENROUTER_API_KEY the real provider fails at construction."""
        import os

        os.environ.pop("OPENROUTER_API_KEY", None)
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openrouter", model="deepseek/deepseek-chat")

        with pytest.raises(UserError, match="OPENROUTER_API_KEY"):
            create_model(config, http_client=mock_client)

    @patch.dict("os.environ", {}, clear=False)
    def test_openrouter_default_model_is_rejected(self) -> None:
        """The shared default model has no vendor/ prefix and is rejected at construction."""
        import os

        os.environ["OPENROUTER_API_KEY"] = "test-key"
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openrouter")

        with pytest.raises(UserError, match="prefixed"):
            create_model(config, http_client=mock_client)

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    def test_unknown_provider_raises_value_error(self) -> None:
        """Unknown provider raises ValueError with helpful message."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        # ModelConfig validates provider via Literal; bypass with object
        config = ModelConfig(provider="openai", model="gpt-4o")
        object.__setattr__(config, "provider", "unknown-provider")

        with pytest.raises(ValueError) as exc_info:
            create_model(config, http_client=mock_client)

        assert "Unsupported provider: unknown-provider" in str(exc_info.value)
        assert "Supported providers:" in str(exc_info.value)
        assert "openrouter" in str(exc_info.value)

    # ------------------------------------------------------------------
    # HTTP client auto-creation
    # ------------------------------------------------------------------

    @patch("akgentic.llm.providers.create_http_client")
    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_http_client_created_when_none(
        self, mock_model_cls, mock_provider_cls, mock_create_client
    ) -> None:
        """create_http_client() is called when http_client=None and passed to provider."""
        mock_create_client.return_value = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai", model="gpt-4o")

        create_model(config)  # no http_client argument

        mock_create_client.assert_called_once()
        mock_provider_cls.assert_called_once_with(http_client=mock_create_client.return_value)

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_provided_http_client_not_replaced(self, mock_model_cls, mock_provider_cls) -> None:
        """Provided http_client is passed through without creating a new one."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai", model="gpt-4o")

        with patch("akgentic.llm.providers.create_http_client") as mock_create_client:
            create_model(config, http_client=mock_client)
            mock_create_client.assert_not_called()

        mock_provider_cls.assert_called_once_with(http_client=mock_client)

    # ------------------------------------------------------------------
    # Optional parameters
    # ------------------------------------------------------------------

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_none_optional_params_produce_no_settings(
        self, mock_model_cls, mock_provider_cls
    ) -> None:
        """When temperature/max_tokens/seed are all None, settings=None is passed."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai", model="gpt-4o")
        # Defaults are all None for optional params

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs.get("settings")
        assert settings is None

    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    def test_max_tokens_passed_in_settings(self, mock_model_cls, mock_provider_cls) -> None:
        """max_tokens is included in ModelSettings when set."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(
            provider="anthropic", model="claude-3-5-sonnet-20241022", max_tokens=512
        )

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings is not None
        assert settings["max_tokens"] == 512

    @patch("pydantic_ai.providers.mistral.MistralProvider")
    @patch("pydantic_ai.models.mistral.MistralModel")
    def test_seed_passed_in_settings(self, mock_model_cls, mock_provider_cls) -> None:
        """seed is included in ModelSettings when set."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="mistral", model="mistral-large-latest", seed=42)

        create_model(config, http_client=mock_client)

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings is not None
        assert settings["seed"] == 42


# ---------------------------------------------------------------------------
# create_model fallback-chain tests
# ---------------------------------------------------------------------------


def _named_model(**kwargs) -> MagicMock:
    """Return a Model-shaped mock stamped with the model_name it was built for.

    FallbackModel.__init__ runs every argument through ``infer_model``, which
    accepts a ``Model`` instance or a ``provider:model`` string and raises on
    anything else — hence ``spec=Model``. Stamping ``model_name`` ties each built
    model back to the ModelConfig it came from, so chain order can be asserted
    independently of the order the factories happened to be called in.
    """
    stub = MagicMock(spec=Model)
    stub.model_name = kwargs["model_name"]
    return stub


class TestCreateModelFallbackChain:
    """Tests for create_model's conditional FallbackModel wrapping."""

    @staticmethod
    def _acme_chain() -> ModelConfig:
        """A homogeneous openai -> anthropic -> azure chain.

        All three support native structured output, so ModelConfig's homogeneity
        guard accepts the chain and these tests exercise create_model rather than
        the validator.
        """
        return ModelConfig(
            provider="openai",
            model="acme-primary",
            fallback_models=[
                ModelConfig(provider="anthropic", model="acme-fallback-1"),
                ModelConfig(provider="azure", model="acme-fallback-2"),
            ],
        )

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_empty_chain_returns_primary_unwrapped(self, mock_model_cls, mock_provider_cls) -> None:
        """The default empty chain returns the primary model itself, not a FallbackModel."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(provider="openai", model="acme-primary")

        result = create_model(config, http_client=mock_client)

        assert result is mock_model_cls.return_value
        assert not isinstance(result, FallbackModel)

    @patch.dict("os.environ", {"AZURE_OPENAI_ENDPOINT": "https://acme.openai.azure.com"})
    @patch("pydantic_ai.providers.azure.AzureProvider")
    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_non_empty_chain_returns_fallback_model(
        self,
        mock_openai_cls,
        mock_anthropic_cls,
        mock_openai_provider,
        mock_anthropic_provider,
        mock_azure_provider,
    ) -> None:
        """A non-empty chain returns a FallbackModel wrapping primary + every entry."""
        mock_openai_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_anthropic_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_client = MagicMock(spec=httpx2.AsyncClient)

        result = create_model(self._acme_chain(), http_client=mock_client)

        assert isinstance(result, FallbackModel)
        assert len(result.models) == 3

    @patch.dict("os.environ", {"AZURE_OPENAI_ENDPOINT": "https://acme.openai.azure.com"})
    @patch("pydantic_ai.providers.azure.AzureProvider")
    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_chain_wrapped_in_declaration_order(
        self,
        mock_openai_cls,
        mock_anthropic_cls,
        mock_openai_provider,
        mock_anthropic_provider,
        mock_azure_provider,
    ) -> None:
        """FallbackModel.models follows the config's declaration order, primary first.

        Each built model carries the model_name of the ModelConfig it came from, so
        a reversed chain fails here — a count-only assertion would not catch it.
        """
        mock_openai_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_anthropic_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_client = MagicMock(spec=httpx2.AsyncClient)

        result = create_model(self._acme_chain(), http_client=mock_client)

        assert isinstance(result, FallbackModel)
        assert [model.model_name for model in result.models] == [
            "acme-primary",
            "acme-fallback-1",
            "acme-fallback-2",
        ]

    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_single_entry_chain_wraps_in_order(
        self,
        mock_openai_cls,
        mock_anthropic_cls,
        mock_openai_provider,
        mock_anthropic_provider,
    ) -> None:
        """A one-entry chain still wraps, primary first."""
        mock_openai_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_anthropic_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(
            provider="openai",
            model="acme-primary",
            fallback_models=[ModelConfig(provider="anthropic", model="contoso-standby")],
        )

        result = create_model(config, http_client=mock_client)

        assert isinstance(result, FallbackModel)
        assert [model.model_name for model in result.models] == [
            "acme-primary",
            "contoso-standby",
        ]

    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_every_entry_built_with_the_same_http_client(
        self,
        mock_openai_cls,
        mock_anthropic_cls,
        mock_openai_provider,
        mock_anthropic_provider,
    ) -> None:
        """The caller's http_client reaches the primary's provider and the fallback's."""
        mock_openai_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_anthropic_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(
            provider="openai",
            model="acme-primary",
            fallback_models=[ModelConfig(provider="anthropic", model="contoso-standby")],
        )

        create_model(config, http_client=mock_client)

        mock_openai_provider.assert_called_once_with(http_client=mock_client)
        mock_anthropic_provider.assert_called_once_with(http_client=mock_client)

    @patch.dict("os.environ", {"AZURE_OPENAI_ENDPOINT": "https://acme.openai.azure.com"})
    @patch("pydantic_ai.providers.azure.AzureProvider")
    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_third_entry_also_gets_the_caller_http_client(
        self,
        mock_openai_cls,
        mock_anthropic_cls,
        mock_openai_provider,
        mock_anthropic_provider,
        mock_azure_provider,
    ) -> None:
        """Every entry, not just the first — the deepest link of a 3-model chain too.

        A two-entry chain cannot distinguish "the loop passes the client" from "the
        loop passes it to the first iteration only"; the azure entry is last and uses
        a different provider class, so it pins the whole comprehension.
        """
        mock_openai_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_anthropic_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_client = MagicMock(spec=httpx2.AsyncClient)

        create_model(self._acme_chain(), http_client=mock_client)

        mock_openai_provider.assert_called_once_with(http_client=mock_client)
        mock_anthropic_provider.assert_called_once_with(http_client=mock_client)
        mock_azure_provider.assert_called_once_with(
            azure_endpoint="https://acme.openai.azure.com",
            http_client=mock_client,
        )

    @patch("akgentic.llm.providers.create_http_client")
    @patch("pydantic_ai.providers.anthropic.AnthropicProvider")
    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.anthropic.AnthropicModel")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_auto_created_client_shared_across_the_chain(
        self,
        mock_openai_cls,
        mock_anthropic_cls,
        mock_openai_provider,
        mock_anthropic_provider,
        mock_create_client,
    ) -> None:
        """With http_client=None, one client is created and reused by every entry."""
        mock_openai_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_anthropic_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_create_client.return_value = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(
            provider="openai",
            model="acme-primary",
            fallback_models=[ModelConfig(provider="anthropic", model="contoso-standby")],
        )

        create_model(config)  # no http_client argument

        mock_create_client.assert_called_once()
        mock_openai_provider.assert_called_once_with(http_client=mock_create_client.return_value)
        mock_anthropic_provider.assert_called_once_with(http_client=mock_create_client.return_value)

    @patch("pydantic_ai.providers.openai.OpenAIProvider")
    @patch("pydantic_ai.models.openai.OpenAIResponsesModel")
    def test_unsupported_provider_in_fallback_entry_raises(
        self, mock_model_cls, mock_provider_cls
    ) -> None:
        """An unsupported provider in a fallback entry raises the primary path's ValueError."""
        mock_model_cls.side_effect = lambda **kwargs: _named_model(**kwargs)
        mock_client = MagicMock(spec=httpx2.AsyncClient)
        config = ModelConfig(
            provider="openai",
            model="acme-primary",
            fallback_models=[ModelConfig(provider="openai", model="contoso-standby")],
        )
        # ModelConfig validates provider via Literal; bypass on the fallback entry only
        object.__setattr__(config.fallback_models[0], "provider", "unknown-provider")

        with pytest.raises(ValueError) as exc_info:
            create_model(config, http_client=mock_client)

        assert "Unsupported provider: unknown-provider" in str(exc_info.value)
        assert "Supported providers:" in str(exc_info.value)

    def test_unsupported_provider_message_identical_in_both_positions(self) -> None:
        """The fallback path's error is the primary path's error, not a variant of it."""
        mock_client = MagicMock(spec=httpx2.AsyncClient)

        primary_only = ModelConfig(provider="openai", model="acme-primary")
        object.__setattr__(primary_only, "provider", "unknown-provider")
        with pytest.raises(ValueError) as primary_exc:
            create_model(primary_only, http_client=mock_client)

        with_fallback = ModelConfig(
            provider="openai",
            model="acme-primary",
            fallback_models=[ModelConfig(provider="openai", model="contoso-standby")],
        )
        object.__setattr__(with_fallback.fallback_models[0], "provider", "unknown-provider")
        with (
            patch("pydantic_ai.providers.openai.OpenAIProvider"),
            patch("pydantic_ai.models.openai.OpenAIResponsesModel"),
        ):
            with pytest.raises(ValueError) as fallback_exc:
                create_model(with_fallback, http_client=mock_client)

        assert str(fallback_exc.value) == str(primary_exc.value)


# ---------------------------------------------------------------------------
# OpenRouter host routing (openrouter_provider)
# ---------------------------------------------------------------------------


def _chat_completion_body() -> dict[str, object]:
    """A minimal valid OpenAI chat-completion response."""
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "google/gemma-4-31b-it",
        "provider": "DeepInfra",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }


def _anthropic_message_body() -> dict[str, object]:
    """A minimal valid Anthropic messages response."""
    return {
        "id": "msg-1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }


class TestOpenRouterRouting:
    """openrouter_provider reaches each OpenRouterModel, and only there."""

    @patch("pydantic_ai.providers.openrouter.OpenRouterProvider")
    @patch("pydantic_ai.models.openrouter.OpenRouterModel")
    def test_routing_merged_with_core_settings(
        self, mock_model_cls: MagicMock, mock_provider_cls: MagicMock
    ) -> None:
        """Settings carry every core setting plus the exclude_none routing dump."""
        config = ModelConfig(
            provider="openrouter",
            model="google/gemma-4-31b-it",
            temperature=0.2,
            max_tokens=500,
            openrouter_provider=OpenRouterRouting(
                only=["deepinfra/turbo"], allow_fallbacks=False, require_parameters=True
            ),
        )

        create_model(config, http_client=MagicMock(spec=httpx2.AsyncClient))

        assert mock_model_cls.call_args.kwargs["settings"] == {
            "temperature": 0.2,
            "max_tokens": 500,
            "openrouter_provider": {
                "only": ["deepinfra/turbo"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        }

    @patch("pydantic_ai.providers.openrouter.OpenRouterProvider")
    @patch("pydantic_ai.models.openrouter.OpenRouterModel")
    def test_routing_alone_without_core_settings(
        self, mock_model_cls: MagicMock, mock_provider_cls: MagicMock
    ) -> None:
        """Routing with no core setting still yields settings carrying the routing."""
        config = ModelConfig(
            provider="openrouter",
            model="google/gemma-4-31b-it",
            openrouter_provider=OpenRouterRouting(sort="price"),
        )

        create_model(config, http_client=MagicMock(spec=httpx2.AsyncClient))

        assert mock_model_cls.call_args.kwargs["settings"] == {
            "openrouter_provider": {"sort": "price"}
        }

    @pytest.mark.parametrize(
        "core",
        [{}, {"temperature": 0.3, "seed": 1}],
        ids=["no-core", "with-core"],
    )
    @pytest.mark.parametrize("routing", [None, OpenRouterRouting()], ids=["unset", "empty"])
    def test_unset_or_empty_routing_equals_core_settings(
        self, core: dict[str, object], routing: OpenRouterRouting | None
    ) -> None:
        """No routing (or an empty block) passes exactly _build_core_settings(config)."""
        config = ModelConfig(
            provider="openrouter",
            model="deepseek/deepseek-chat",
            openrouter_provider=routing,
            **core,
        )
        with (
            patch("pydantic_ai.providers.openrouter.OpenRouterProvider"),
            patch("pydantic_ai.models.openrouter.OpenRouterModel") as mock_model_cls,
        ):
            create_model(config, http_client=MagicMock(spec=httpx2.AsyncClient))

        settings = mock_model_cls.call_args.kwargs["settings"]
        assert settings == providers._build_core_settings(config)
        assert settings == (core or None)

    def test_fallback_entries_route_independently(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Each built model carries only its own routing; none inherits the primary's."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        config = ModelConfig(
            provider="openrouter",
            model="google/gemini-2.5-pro",
            openrouter_provider=OpenRouterRouting(only=["host-a"]),
            fallback_models=[
                ModelConfig(
                    provider="openrouter",
                    model="google/gemini-2.5-flash",
                    openrouter_provider=OpenRouterRouting(only=["host-b"]),
                ),
                ModelConfig(provider="openrouter", model="openai/gpt-4o"),
            ],
        )

        model = create_model(config, http_client=httpx2.AsyncClient())

        assert isinstance(model, FallbackModel)
        primary, routed_fallback, bare_fallback = model.models
        assert primary.settings is not None
        assert primary.settings["openrouter_provider"]["only"] == ["host-a"]
        assert routed_fallback.settings is not None
        assert routed_fallback.settings["openrouter_provider"]["only"] == ["host-b"]
        assert "openrouter_provider" not in (bare_fallback.settings or {})

    def test_routing_stays_out_of_run_level_settings(self) -> None:
        """create_model_settings never carries openrouter_provider (it applies chain-wide)."""
        config = ModelConfig(
            provider="openrouter",
            model="deepseek/deepseek-chat",
            max_tokens=100,
            openrouter_provider=OpenRouterRouting(only=["deepinfra/turbo"]),
        )

        settings = create_model_settings(config)

        assert settings is not None
        assert "openrouter_provider" not in settings

    def test_native_output_classification_ignores_routing(self) -> None:
        """require_parameters does not change the vendor-prefix classifier."""
        routing = OpenRouterRouting(require_parameters=True)
        deepseek = ModelConfig(
            provider="openrouter", model="deepseek/deepseek-chat", openrouter_provider=routing
        )
        google = ModelConfig(
            provider="openrouter", model="google/gemini-2.5-flash", openrouter_provider=routing
        )
        google_unrouted = ModelConfig(provider="openrouter", model="google/gemini-2.5-flash")

        assert _supports_native_output(deepseek) is False
        assert _supports_native_output(google) is True
        assert _supports_native_output(google_unrouted) is True

    async def test_routing_reaches_the_outgoing_request_body(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Wire-level guard: the HTTP body's provider object carries the routing."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        bodies: list[dict[str, object]] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            bodies.append(json.loads(request.content))
            return httpx2.Response(200, json=_chat_completion_body())

        config = ModelConfig(
            provider="openrouter",
            model="google/gemma-4-31b-it",
            openrouter_provider=OpenRouterRouting(
                only=["deepinfra/turbo"], allow_fallbacks=False, require_parameters=True
            ),
        )
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        model = create_model(config, http_client=http_client)

        result = await Agent(model).run("hi")

        assert result.output == "ok"
        assert len(bodies) == 1
        provider_obj = bodies[0]["provider"]
        assert isinstance(provider_obj, dict)
        assert provider_obj["only"] == ["deepinfra/turbo"]
        assert provider_obj["allow_fallbacks"] is False
        assert provider_obj["require_parameters"] is True

    async def test_no_routing_sends_no_provider_object(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without routing the request body has no provider object."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        bodies: list[dict[str, object]] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            bodies.append(json.loads(request.content))
            return httpx2.Response(200, json=_chat_completion_body())

        config = ModelConfig(provider="openrouter", model="google/gemma-4-31b-it")
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))

        await Agent(create_model(config, http_client=http_client)).run("hi")

        assert len(bodies) == 1
        assert "provider" not in bodies[0]
