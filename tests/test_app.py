from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tokengate.app import MAX_INPUT_BYTES, create_app
from tokengate.providers import (
    ChatMessage,
    Completion,
    DemoProvider,
    Provider,
    ProviderRejected,
    ProviderUnreachable,
)
from tokengate.store import Store

ADMIN = {"Authorization": "Bearer admin-secret"}
BODY: dict[str, Any] = {
    "model": "claude-opus-5-6",
    "max_tokens": 1_000,
    "messages": [{"role": "user", "content": "Hello"}],
}


class StubProvider:
    def __init__(self, result: Completion | Exception) -> None:
        self.result = result
        self.calls = 0

    def complete(
        self, model: str, max_tokens: int, system: str | None, messages: list[ChatMessage]
    ) -> Completion:
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def setup(
    tmp_path: Path, provider: Provider, budget: float = 1
) -> tuple[TestClient, dict[str, str]]:
    client = TestClient(create_app(Store(tmp_path / "test.db"), provider, "admin-secret"))
    created = client.post(
        "/admin/keys", json={"name": "team", "monthly_budget_usd": budget}, headers=ADMIN
    )
    assert created.status_code == 201
    return client, {"Authorization": f"Bearer {created.json()['key']}"}


def charged(client: TestClient, auth: dict[str, str]) -> float:
    return float(client.get("/v1/usage", headers=auth).json()["charged_usd"])


def test_charges_the_real_cost(tmp_path: Path) -> None:
    client, auth = setup(tmp_path, StubProvider(Completion({"id": "msg_1"}, 100, 50)))
    response = client.post("/v1/messages", json=BODY, headers=auth)

    assert response.status_code == 200
    assert response.json() == {"id": "msg_1"}
    # 100 * $4 / 1M + 50 * $20 / 1M
    assert response.headers["x-tokengate-cost-usd"] == "0.001400000"
    usage = client.get("/v1/usage", headers=auth).json()
    assert usage["charged_usd"] == 0.0014
    assert (usage["requests"], usage["input_tokens"], usage["output_tokens"]) == (1, 100, 50)


def test_over_budget_requests_never_reach_the_provider(tmp_path: Path) -> None:
    provider = StubProvider(Completion({}, 1, 1))
    client, auth = setup(tmp_path, provider, budget=0.001)
    assert client.post("/v1/messages", json=BODY, headers=auth).status_code == 402
    assert provider.calls == 0


def test_rejected_requests_are_free(tmp_path: Path) -> None:
    client, auth = setup(tmp_path, StubProvider(ProviderRejected(429, "slow down", "7")))
    response = client.post("/v1/messages", json=BODY, headers=auth)
    assert response.status_code == 429
    assert response.headers["retry-after"] == "7"
    assert charged(client, auth) == 0


def test_unknown_outcomes_stay_charged(tmp_path: Path) -> None:
    client, auth = setup(tmp_path, StubProvider(ProviderUnreachable()))
    assert client.post("/v1/messages", json=BODY, headers=auth).status_code == 504
    assert charged(client, auth) > 0


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
@pytest.mark.parametrize(
    ("method", "path"), [("POST", "/v1/messages"), ("GET", "/v1/usage"), ("POST", "/admin/keys")]
)
def test_authentication_is_required(
    tmp_path: Path, headers: dict[str, str], method: str, path: str
) -> None:
    client, _ = setup(tmp_path, DemoProvider())
    assert client.request(method, path, headers=headers, json=BODY).status_code == 401


def test_a_user_key_is_not_an_admin_key(tmp_path: Path) -> None:
    client, auth = setup(tmp_path, DemoProvider())
    new_key = {"name": "other", "monthly_budget_usd": 1}
    assert client.post("/admin/keys", json=new_key, headers=auth).status_code == 401


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({"model": "unknown"}, 400),
        ({"messages": [{"role": "user", "content": "x" * (MAX_INPUT_BYTES + 1)}]}, 413),
        ({"messages": []}, 422),
        ({"tools": []}, 422),
    ],
)
def test_invalid_requests(tmp_path: Path, change: dict[str, Any], status: int) -> None:
    client, auth = setup(tmp_path, DemoProvider())
    assert client.post("/v1/messages", json=BODY | change, headers=auth).status_code == status
    assert charged(client, auth) == 0


def test_duplicate_names_are_refused(tmp_path: Path) -> None:
    client, _ = setup(tmp_path, DemoProvider())
    new_key = {"name": "team", "monthly_budget_usd": 1}
    assert client.post("/admin/keys", json=new_key, headers=ADMIN).status_code == 409


def test_dashboard_and_health(tmp_path: Path) -> None:
    client, _ = setup(tmp_path, DemoProvider())
    assert "tokengate" in client.get("/").text
    assert client.get("/healthz").json() == {"status": "ok"}
