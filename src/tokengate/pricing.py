"""Token prices and cost calculation.

All money is stored as whole nanodollars (1 USD = 1_000_000_000). Every price
below is a whole number in that unit, so costs are exact and never rounded.
"""

from dataclasses import dataclass

NANO_PER_USD = 1_000_000_000

# Allowance for tokens the provider adds around the text (roles, separators).
OVERHEAD_TOKENS_PER_REQUEST = 500
OVERHEAD_TOKENS_PER_MESSAGE = 20


@dataclass(frozen=True)
class Price:
    """Nanodollars per token. $4 per million tokens equals 4_000."""

    input: int
    output: int


# Anthropic list prices, checked December 2026.
# Haiku costs more for prompts above 100K tokens. The API rejects inputs that
# large (see MAX_INPUT_BYTES in app.py), so one price per model is enough.
PRICES: dict[str, Price] = {
    "claude-opus-5-6": Price(input=4_000, output=20_000),
    "claude-sonnet-5-6": Price(input=2_000, output=10_000),
    "claude-haiku-5-5": Price(input=100, output=500),
}


def cost(model: str, input_tokens: int, output_tokens: int) -> int:
    price = PRICES[model]
    return input_tokens * price.input + output_tokens * price.output


def worst_case_cost(model: str, texts: list[str], max_tokens: int) -> int:
    """Estimate the most a request can cost, before sending it.

    A text token covers at least one byte, so the UTF-8 length is a safe upper
    limit for the input. It is usually several times too high, but the
    difference is only held while the request is running.
    """
    input_limit = (
        sum(len(text.encode()) for text in texts)
        + OVERHEAD_TOKENS_PER_REQUEST
        + OVERHEAD_TOKENS_PER_MESSAGE * len(texts)
    )
    return cost(model, input_limit, max_tokens)


def to_usd(nano: int) -> float:
    """Convert for display only. Never calculate with the result."""
    return nano / NANO_PER_USD
