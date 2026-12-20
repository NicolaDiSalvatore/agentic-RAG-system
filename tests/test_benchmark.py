"""Tests for the latency and cost arithmetic in scripts/benchmark.py."""

import pytest

from scripts.benchmark import cost_usd, summarize


def _tokens(model: str, direction: str) -> tuple:
    return (("direction", direction), ("model", model), ("provider", "groq"))


def test_cost_prices_each_model_and_direction():
    tokens = {
        _tokens("openai/gpt-oss-120b", "input"): 1_000_000,
        _tokens("openai/gpt-oss-120b", "output"): 1_000_000,
        _tokens("openai/gpt-oss-20b", "input"): 1_000_000,
    }
    assert cost_usd(tokens) == pytest.approx(0.33 + 0.71 + 0.17)


def test_cost_rejects_a_model_without_a_price():
    with pytest.raises(KeyError):
        cost_usd({_tokens("unknown", "input"): 1})


def test_summary_keeps_timeouts_in_latency_but_not_in_cost():
    ok = {
        "answer_status": "ok", "seconds": 2.0, "llm_attempts": 1, "llm_successes": 1,
        "input_tokens": 100, "output_tokens": 10, "cost_usd": 0.001,
    }
    failed = ok | {
        "answer_status": "timeout", "seconds": 46.0, "llm_attempts": 2, "llm_successes": 0,
        "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
    }
    report = summarize([ok, failed])
    assert (report["answered"], report["timed_out"], report["failed_llm_attempts"]) == (1, 1, 2)
    assert report["max_seconds"] == 46.0
    assert report["max_answered_seconds"] == 2.0
    assert report["mean_input_tokens"] == 100
    assert report["usd_per_1000_answers"] == 1.0
