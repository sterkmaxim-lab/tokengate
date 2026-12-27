# tokengate

A small gateway between your apps and an LLM API that enforces **hard monthly spending limits per key**.

LLM bills are easy to run up: one buggy loop can spend a month's budget overnight. tokengate gives each
app or teammate their own key and budget, and refuses a request *before* it is sent if it could go over.

![Usage page showing the remaining budget](docs/dashboard.png)

## Try it

You need [uv](https://docs.astral.sh/uv/). Demo mode returns canned answers, so there is no account and no cost.

```bash
uv sync
export TOKENGATE_ADMIN_TOKEN=change-me
uv run uvicorn --factory tokengate.app:app_from_env
```

In a second terminal, create a key with a $5 budget and use it:

```bash
curl localhost:8000/admin/keys -H "Authorization: Bearer change-me" \
  -H "Content-Type: application/json" -d '{"name": "my-app", "monthly_budget_usd": 5}'

curl localhost:8000/v1/messages -H "Authorization: Bearer tg_YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "claude-opus-5-6", "max_tokens": 500, "messages": [{"role": "user", "content": "Hello"}]}'
```

Open <http://localhost:8000> to see the remaining budget, or <http://localhost:8000/docs> for the API reference.

## How the limit holds

The simple approach is to check the balance, call the model, then add the cost. It breaks under load: ten
requests can all see the same $1 left, and all go through. tokengate reserves the money first.

```mermaid
sequenceDiagram
    participant App
    participant tokengate
    participant Ledger as SQLite ledger
    participant LLM
    App->>tokengate: POST /v1/messages
    tokengate->>Ledger: reserve worst-case cost (atomic)
    alt over budget
        tokengate-->>App: 402, nothing sent
    else fits
        tokengate->>LLM: request
        LLM-->>tokengate: answer + token usage
        tokengate->>Ledger: replace reservation with real cost
        tokengate-->>App: answer
    end
```

[A test](tests/test_store.py) sends 50 parallel reservations at a budget with room for 10, and exactly 10 pass.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Reserve the worst case, settle later | Parallel requests cannot overspend | Near the limit, a request may be refused although its real cost would have fit |
| Input limit = its size in bytes | A token covers at least one byte, so no extra API call is needed | Reserves several times too much for a moment |
| A timeout stays fully charged | The provider may have billed it | The user can pay for an answer they never got |
| No automatic retries | A retry after a timeout could be billed twice | Callers handle retries themselves |
| Whole nanodollars, no floats | Sums are exact | Converted to dollars for display |
| SQLite | No server to run, and its write lock is all the reservation needs | One machine only; PostgreSQL with a row lock per key would be the next step |
| Unknown request fields are refused | Tools or fast mode have prices the gateway does not know | Fewer features |

## Limits

- Text only: no streaming, tools, images or prompt caching.
- Prices are [kept in code](src/tokengate/pricing.py) and must be updated by hand.
- If the server crashes mid-request, that reservation stays charged until the month ends (UTC).
- Automatic fallback to another model is not enabled, because it would bill at a different price.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `TOKENGATE_ADMIN_TOKEN` | required | Token for creating keys |
| `TOKENGATE_PROVIDER` | `demo` | `demo` or `anthropic` |
| `TOKENGATE_DB` | `tokengate.db` | Database file |

For real answers, set `TOKENGATE_PROVIDER=anthropic` and sign in with `ant auth login` or set `ANTHROPIC_API_KEY`
([ant CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)). Put HTTPS in front before
exposing it to a network.

## Development

```bash
uv run pytest --cov=tokengate
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

Built with the help of Claude Code.
