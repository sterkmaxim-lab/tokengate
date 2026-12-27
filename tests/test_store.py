from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tokengate.store import ApiKey, BudgetExceeded, Store

MODEL = "claude-haiku-5-5"


def make_key(store: Store, budget: int) -> ApiKey:
    key = store.find_key(store.create_key("team", budget))
    assert key is not None
    return key


def test_parallel_requests_cannot_overspend(tmp_path: Path) -> None:
    store = Store(tmp_path / "test.db")
    key = make_key(store, budget=1_000)

    def try_reserve(_: int) -> bool:
        try:
            store.reserve(key, MODEL, 100)
        except BudgetExceeded:
            return False
        return True

    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(try_reserve, range(50)))

    assert results.count(True) == 10
    assert store.usage(key).charged_nano == 1_000


def test_settling_frees_the_unused_part(tmp_path: Path) -> None:
    store = Store(tmp_path / "test.db")
    key = make_key(store, budget=1_000)
    request_id = store.reserve(key, MODEL, 1_000)
    with pytest.raises(BudgetExceeded):
        store.reserve(key, MODEL, 1)

    store.settle(request_id, 300, input_tokens=2, output_tokens=1)

    assert store.usage(key).remaining_nano == 700
    store.reserve(key, MODEL, 700)


def test_a_settled_request_cannot_be_released(tmp_path: Path) -> None:
    store = Store(tmp_path / "test.db")
    key = make_key(store, budget=1_000)
    request_id = store.reserve(key, MODEL, 500)
    store.settle(request_id, 300, 2, 1)
    store.release(request_id)
    assert store.usage(key).charged_nano == 300


def test_budget_resets_each_month(tmp_path: Path) -> None:
    now = datetime(2026, 1, 31, 23, 59, tzinfo=UTC)
    store = Store(tmp_path / "test.db", now=lambda: now)
    key = make_key(store, budget=100)
    store.reserve(key, MODEL, 100)

    now = datetime(2026, 2, 1, tzinfo=UTC)

    assert store.usage(key).remaining_nano == 100
    store.reserve(key, MODEL, 100)


def test_plain_key_is_not_stored(tmp_path: Path) -> None:
    path = tmp_path / "test.db"
    key = Store(path).create_key("team", 100)
    assert key.encode() not in path.read_bytes()
