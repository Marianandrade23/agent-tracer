"""Estimate the USD cost of an LLM call from its token counts.

Prices are USD per 1 million tokens, at standard list price (no batch or cache
discounts). Providers change prices often, so treat this table as a starting point:
check your provider's pricing page and use ``register_price()`` to add or override
models, including Azure deployment names.

A model that isn't in the table gets a cost of ``None`` and is reported as
"unpriced". agent-tracer never guesses a number.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float


PRICES: dict[str, Price] = {
    "gpt-4o": Price(2.50, 10.00),
    "gpt-4o-mini": Price(0.15, 0.60),
    "gpt-4.1": Price(2.00, 8.00),
    "gpt-4.1-mini": Price(0.40, 1.60),
    "gpt-4.1-nano": Price(0.10, 0.40),
    "o4-mini": Price(1.10, 4.40),
    "gemini-2.5-pro": Price(1.25, 10.00),
    "gemini-2.5-flash": Price(0.30, 2.50),
    "claude-sonnet-4": Price(3.00, 15.00),
    "claude-haiku-4-5": Price(1.00, 5.00),
}


def register_price(model: str, input_per_mtok: float, output_per_mtok: float) -> None:
    """Add or override the price of a model (USD per 1M tokens)."""
    PRICES[model.lower()] = Price(input_per_mtok, output_per_mtok)


def lookup(model: str) -> Price | None:
    """Find the price for a model name.

    Matches exact names and dated versions (``gpt-4o-mini-2024-07-18``), ignores a
    provider prefix (``openai/gpt-4o``), and prefers the longest match, so
    ``gpt-4o-mini`` never gets the ``gpt-4o`` price.
    """
    name = model.lower().rsplit("/", 1)[-1]
    matches = [key for key in PRICES if name == key or name.startswith((f"{key}-", f"{key}@"))]
    return PRICES[max(matches, key=len)] if matches else None


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost of one call in USD, or None when the model has no known price."""
    price = lookup(model)
    if price is None:
        return None
    total = input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok
    return round(total / 1_000_000, 10)
