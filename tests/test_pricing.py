import pytest

from agent_tracer import pricing


@pytest.fixture(autouse=True)
def restore_prices():
    saved = dict(pricing.PRICES)
    yield
    pricing.PRICES.clear()
    pricing.PRICES.update(saved)


def test_exact_model_price():
    # 1M input tokens of gpt-4o-mini cost $0.15, 1M output tokens cost $0.60.
    assert pricing.cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)


def test_dated_version_uses_longest_matching_family():
    assert pricing.lookup("gpt-4o-mini-2024-07-18") == pricing.PRICES["gpt-4o-mini"]
    assert pricing.lookup("gpt-4o-2024-08-06") == pricing.PRICES["gpt-4o"]
    assert pricing.lookup("gpt-4.1-nano-2025-04-14") == pricing.PRICES["gpt-4.1-nano"]


def test_provider_prefix_and_case_are_ignored():
    assert pricing.lookup("openai/GPT-4o") == pricing.PRICES["gpt-4o"]


def test_unknown_model_is_unpriced_not_zero():
    assert pricing.cost_usd("my-local-llama", 1000, 1000) is None
    # A different model that merely starts with a known name must not match.
    assert pricing.lookup("gpt-4oops") is None


def test_register_price_for_azure_deployment():
    pricing.register_price("prod-chat-deployment", 1.0, 2.0)
    assert pricing.cost_usd("prod-chat-deployment", 500_000, 250_000) == pytest.approx(1.0)
