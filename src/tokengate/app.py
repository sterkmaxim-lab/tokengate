"""HTTP API."""

import os
import secrets
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from tokengate.pricing import NANO_PER_USD, PRICES, cost, to_usd, worst_case_cost
from tokengate.providers import (
    AnthropicProvider,
    ChatMessage,
    DemoProvider,
    Provider,
    ProviderRejected,
    ProviderUnreachable,
)
from tokengate.store import ApiKey, BudgetExceeded, DuplicateName, Store

MAX_INPUT_BYTES = 90_000
DASHBOARD = Path(__file__).parent / "static" / "index.html"


class StrictModel(BaseModel):
    # Unknown fields are refused rather than dropped. Options such as tools or
    # fast mode have their own prices, which this gateway does not know.
    model_config = ConfigDict(extra="forbid")


class MessageIn(StrictModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class MessagesRequest(StrictModel):
    model: str
    max_tokens: int = Field(ge=1, le=16_000)
    system: str | None = Field(default=None, min_length=1)
    messages: list[MessageIn] = Field(min_length=1, max_length=200)


class NewKey(StrictModel):
    name: str = Field(min_length=1, max_length=100)
    monthly_budget_usd: float = Field(ge=0, le=1_000_000, allow_inf_nan=False)


class CreatedKey(BaseModel):
    name: str
    key: str


class UsageOut(BaseModel):
    name: str
    month: str
    budget_usd: float
    charged_usd: float
    remaining_usd: float
    requests: int
    input_tokens: int
    output_tokens: int


bearer = HTTPBearer(auto_error=False)
Credentials = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]


def unauthorized() -> HTTPException:
    return HTTPException(401, "Missing or invalid key", headers={"WWW-Authenticate": "Bearer"})


def create_app(store: Store, provider: Provider, admin_token: str) -> FastAPI:
    if not admin_token:
        raise ValueError("admin_token must not be empty")

    app = FastAPI(title="tokengate", version="0.1.0")

    def current_key(credentials: Credentials) -> ApiKey:
        key = store.find_key(credentials.credentials) if credentials else None
        if key is None:
            raise unauthorized()
        return key

    def require_admin(credentials: Credentials) -> None:
        given = credentials.credentials if credentials else ""
        if not secrets.compare_digest(given.encode(), admin_token.encode()):
            raise unauthorized()

    @app.post("/v1/messages")
    def create_message(
        request: MessagesRequest, response: Response, key: Annotated[ApiKey, Depends(current_key)]
    ) -> dict[str, Any]:
        if request.model not in PRICES:
            raise HTTPException(400, f"Unknown model. Available: {', '.join(PRICES)}")
        texts = [m.content for m in request.messages]
        if request.system is not None:
            texts.append(request.system)
        if sum(len(text.encode()) for text in texts) > MAX_INPUT_BYTES:
            raise HTTPException(413, f"Input is larger than {MAX_INPUT_BYTES} bytes")

        try:
            request_id = store.reserve(
                key, request.model, worst_case_cost(request.model, texts, request.max_tokens)
            )
        except BudgetExceeded:
            raise HTTPException(
                402, "This request could exceed the remaining monthly budget"
            ) from None

        try:
            completion = provider.complete(
                request.model,
                request.max_tokens,
                request.system,
                [ChatMessage(m.role, m.content) for m in request.messages],
            )
        except ProviderRejected as error:
            store.release(request_id)
            headers = {"Retry-After": error.retry_after} if error.retry_after else None
            raise HTTPException(error.status_code, error.message, headers=headers) from error
        except ProviderUnreachable as error:
            # It may have been billed, so the reservation stays charged.
            raise HTTPException(504, "The provider did not answer") from error

        cost_nano = cost(request.model, completion.input_tokens, completion.output_tokens)
        store.settle(request_id, cost_nano, completion.input_tokens, completion.output_tokens)
        response.headers["X-Tokengate-Cost-Usd"] = f"{to_usd(cost_nano):.9f}"
        return completion.body

    @app.get("/v1/usage")
    def read_usage(key: Annotated[ApiKey, Depends(current_key)]) -> UsageOut:
        usage = store.usage(key)
        return UsageOut(
            name=key.name,
            month=usage.month,
            budget_usd=to_usd(usage.budget_nano),
            charged_usd=to_usd(usage.charged_nano),
            remaining_usd=to_usd(usage.remaining_nano),
            requests=usage.requests,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )

    @app.post("/admin/keys", status_code=201, dependencies=[Depends(require_admin)])
    def create_key(new_key: NewKey) -> CreatedKey:
        try:
            key = store.create_key(new_key.name, round(new_key.monthly_budget_usd * NANO_PER_USD))
        except DuplicateName:
            raise HTTPException(409, "A key with this name already exists") from None
        return CreatedKey(name=new_key.name, key=key)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(DASHBOARD)

    return app


def app_from_env() -> FastAPI:
    """Entry point for uvicorn. See the configuration table in the README."""
    admin_token = os.environ.get("TOKENGATE_ADMIN_TOKEN", "")
    if not admin_token:
        raise SystemExit("Set TOKENGATE_ADMIN_TOKEN to a long random value")
    name = os.environ.get("TOKENGATE_PROVIDER", "demo")
    provider: Provider
    if name == "demo":
        provider = DemoProvider()
    elif name == "anthropic":
        provider = AnthropicProvider()
    else:
        raise SystemExit("TOKENGATE_PROVIDER must be 'demo' or 'anthropic'")
    store = Store(Path(os.environ.get("TOKENGATE_DB", "tokengate.db")))
    return create_app(store, provider, admin_token)
