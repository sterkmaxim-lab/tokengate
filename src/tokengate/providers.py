"""The model providers behind the gateway."""

from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

import anthropic
from anthropic.types import MessageParam


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class Completion:
    body: dict[str, Any]
    input_tokens: int
    output_tokens: int


class ProviderRejected(Exception):
    """The provider answered with an error, so nothing was billed."""

    def __init__(self, status_code: int, message: str, retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.retry_after = retry_after


class ProviderUnreachable(Exception):
    """No answer arrived. The request may or may not have been billed."""


class Provider(Protocol):
    def complete(
        self, model: str, max_tokens: int, system: str | None, messages: list[ChatMessage]
    ) -> Completion: ...


class DemoProvider:
    """Returns a canned answer, so the project runs without an account or costs."""

    def complete(
        self, model: str, max_tokens: int, system: str | None, messages: list[ChatMessage]
    ) -> Completion:
        text = f"Demo answer to: {messages[-1].content}"
        input_tokens = sum(len(m.content) for m in messages) // 4 + len(system or "") // 4 + 1
        output_tokens = min(max_tokens, len(text) // 4 + 1)
        body = {
            "id": "msg_demo",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }
        return Completion(body, input_tokens, output_tokens)


class AnthropicProvider:
    def __init__(self, client: anthropic.Anthropic | None = None) -> None:
        # No automatic retries: a request that timed out may already be billed,
        # so a silent retry could cost more than was reserved.
        self._client = client or anthropic.Anthropic(max_retries=0)

    def complete(
        self, model: str, max_tokens: int, system: str | None, messages: list[ChatMessage]
    ) -> Completion:
        params = [cast(MessageParam, {"role": m.role, "content": m.content}) for m in messages]
        try:
            message = self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system if system is not None else anthropic.omit,
                messages=params,
            )
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as error:
            # Our credentials are wrong, not the caller's. A 401 would mislead them.
            raise ProviderRejected(502, "The gateway cannot sign in to the provider") from error
        except anthropic.RateLimitError as error:
            retry_after = error.response.headers.get("retry-after")
            raise ProviderRejected(
                429, "The provider's rate limit is reached", retry_after
            ) from error
        except anthropic.APIStatusError as error:
            raise ProviderRejected(error.status_code, error.message) from error
        except anthropic.APIConnectionError as error:  # includes timeouts
            raise ProviderUnreachable from error
        return Completion(
            body=message.model_dump(mode="json"),
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )
