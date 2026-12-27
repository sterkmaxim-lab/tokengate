"""Run the real Anthropic SDK against a fake network, so no account is needed."""

from collections.abc import Callable

import anthropic
import httpx2
import pytest

from tokengate.providers import (
    AnthropicProvider,
    ChatMessage,
    ProviderRejected,
    ProviderUnreachable,
)

MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-6",
    "content": [{"type": "text", "text": "Hi"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 12, "output_tokens": 3},
}


def provider(handler: Callable[[httpx2.Request], httpx2.Response]) -> AnthropicProvider:
    http_client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return AnthropicProvider(
        anthropic.Anthropic(api_key="test", max_retries=0, http_client=http_client)
    )


def ask(p: AnthropicProvider) -> tuple[int, int]:
    result = p.complete("claude-opus-5-6", 100, None, [ChatMessage("user", "Hello")])
    return result.input_tokens, result.output_tokens


def test_reads_token_usage() -> None:
    assert ask(provider(lambda _: httpx2.Response(200, json=MESSAGE))) == (12, 3)


@pytest.mark.parametrize(("upstream", "expected"), [(400, 400), (401, 502), (429, 429), (529, 529)])
def test_maps_error_statuses(upstream: int, expected: int) -> None:
    body = {"type": "error", "error": {"type": "some_error", "message": "no"}}
    with pytest.raises(ProviderRejected) as error:
        ask(provider(lambda _: httpx2.Response(upstream, json=body, headers={"retry-after": "7"})))
    assert error.value.status_code == expected


def test_timeout_has_unknown_outcome() -> None:
    def time_out(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("too slow", request=request)

    with pytest.raises(ProviderUnreachable):
        ask(provider(time_out))
