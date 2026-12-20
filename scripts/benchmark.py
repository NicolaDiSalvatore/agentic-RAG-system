"""Measure latency, tokens and equivalent paid cost per query.

Runs labeled GutenQA questions one at a time through the served graph, with the
API's deadline and call limits. Half start on the simple route and half on the
complex one. Index loading and HTTP overhead are not included, and the pauses
that keep the run under the provider's token rate limit are not timed.

Makes real LLM calls. Stop the API first when using embedded Qdrant.

    python -m scripts.benchmark --questions 20
"""

import argparse
import json
import os
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

# Tracing would add network work to the timings and upload the questions.
os.environ["LANGFUSE_ENABLED"] = "false"

import truststore  # noqa: E402

from src.config import PROJECT_ROOT, settings  # noqa: E402
from src.evaluation.retrieval_gate import load_questions  # noqa: E402
from src.graph.build_graph import build_graph  # noqa: E402
from src.graph.nodes import _get_retriever, route_node  # noqa: E402
from src.observability import metrics  # noqa: E402
from src.resilience import DeadlineExceeded, RequestContext, request_scope  # noqa: E402

# USD per million (input, output) tokens, without the cached-input discount.
# Source: https://console.groq.com/docs/models, read 2026-12-20.
PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}


def _metric_samples(metric, suffix: str) -> dict[tuple, float]:
    """Return a metric's current values, keyed by label values."""
    return {
        tuple(sorted(sample.labels.items())): sample.value
        for family in metric.collect()
        for sample in family.samples
        if sample.name.endswith(suffix)
    }


def _increase(before: dict[tuple, float], after: dict[tuple, float]) -> dict[tuple, float]:
    changes = {key: value - before.get(key, 0.0) for key, value in after.items()}
    return {key: value for key, value in changes.items() if value > 0}


def cost_usd(tokens: dict[tuple, float]) -> float:
    """Price token counts, failing on a model without a listed price."""
    total = 0.0
    for key, count in tokens.items():
        labels = dict(key)
        price_in, price_out = PRICES[labels["model"]]
        total += count * (price_in if labels["direction"] == "input" else price_out) / 1e6
    return total


def pick_questions(count: int, seed: int) -> list[tuple[str, str]]:
    """Alternate questions from both routes, so drift affects them equally."""
    pools: dict[str, list[str]] = {"simple": [], "complex": []}
    for row in load_questions(3000, seed):
        question = str(row["Question"])
        pools[route_node({"question": question})["route"]].append(question)
    pairs = zip(pools["simple"], pools["complex"])
    picked = [item for s, c in pairs for item in (("simple", s), ("complex", c))]
    return picked[:count]


def run_one(graph, route: str, question: str) -> dict:
    context = RequestContext(
        deadline=time.monotonic() + settings.request_timeout_seconds,
        max_llm_calls=settings.llm_max_calls_per_query,
    )
    tokens = _metric_samples(metrics.LLM_TOKENS, "_total")
    nodes = _metric_samples(metrics.NODE_SECONDS, "_sum")
    started = time.perf_counter()
    try:
        with request_scope(context):
            result = graph.invoke({"question": question, "retry_count": 0})
    except DeadlineExceeded:
        result = {"answer_status": "timeout"}
    seconds = time.perf_counter() - started
    used = _increase(tokens, _metric_samples(metrics.LLM_TOKENS, "_total"))
    spent = _increase(nodes, _metric_samples(metrics.NODE_SECONDS, "_sum"))
    return {
        "initial_route": route,
        "question": question,
        "seconds": round(seconds, 3),
        "node_seconds": {dict(key)["node"]: round(value, 3) for key, value in spent.items()},
        "llm_attempts": context.llm_calls,
        "llm_successes": len(context.models_used),
        "models": context.models_used,
        "input_tokens": context.input_tokens,
        "output_tokens": context.output_tokens,
        "cost_usd": round(cost_usd(used), 7),
        "escalated": bool(result.get("escalated")),
        "answer_status": result.get("answer_status"),
        "grounded": bool(result.get("grounded")),
    }


def summarize(rows: list[dict]) -> dict:
    """Summarize latency over every query, and tokens and cost over LLM answers.

    A failed query reports no tokens, so counting it as free would understate the
    cost. The slowest query is given instead of a p95, which a run this small
    cannot estimate.
    """
    answered = [row for row in rows if row["answer_status"] in {"ok", "partial"}]
    seconds = [row["seconds"] for row in rows]
    report = {
        "questions": len(rows),
        "answered": len(answered),
        "timed_out": sum(row["answer_status"] == "timeout" for row in rows),
        "failed_llm_attempts": sum(r["llm_attempts"] - r["llm_successes"] for r in rows),
        "median_seconds": round(statistics.median(seconds), 2),
        "max_seconds": round(max(seconds), 2),
    }
    if answered:
        report |= {
            "max_answered_seconds": round(max(r["seconds"] for r in answered), 2),
            "mean_input_tokens": round(statistics.mean(r["input_tokens"] for r in answered)),
            "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in answered)),
            "usd_per_1000_answers": round(
                1000 * statistics.mean(r["cost_usd"] for r in answered), 2
            ),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--questions", type=int, default=20, help="An even number, at least 4.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tokens-per-minute", type=int, default=8000, help="Provider limit used for pacing."
    )
    parser.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / ".cache" / "eval" / "benchmark.json"
    )
    args = parser.parse_args()
    if args.questions < 4 or args.questions % 2:
        parser.error("--questions must be an even number, at least 4")

    truststore.inject_into_ssl()
    questions = pick_questions(args.questions, args.seed)
    graph = build_graph()
    roles = [role.strip() for role in settings.auth_roles.split(",") if role.strip()]
    _get_retriever(settings.auth_tenant_id, roles).retrieve("warm up")

    rows: list[dict] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for number, (route, question) in enumerate(questions, start=1):
        row = run_one(graph, route, question)
        rows.append(row)
        groups = {"all": rows} | {
            name: [r for r in rows if r["initial_route"] == name] for name in ("simple", "complex")
        }
        report = {
            "measured_at": datetime.now(UTC).isoformat(),
            "config": {
                name: getattr(settings, name)
                for name in (
                    "profile", "llm_provider", "groq_model", "llm_fallback_chain",
                    "retrieval_ranking", "enable_reranker", "embedding_model",
                )
            },
            "embedded_qdrant": not settings.qdrant_url,
            "seed": args.seed,
            "summary": {name: summarize(g) for name, g in groups.items() if g},
            "rows": rows,
        }
        # Saved after every question, so an interrupted run keeps its paid results.
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"{number}/{len(questions)} {route} {row['seconds']}s "
            f"{row['input_tokens']}+{row['output_tokens']} tokens "
            f"{row['llm_successes']}/{row['llm_attempts']} calls {row['answer_status']}",
            flush=True,
        )
        if number < len(questions):
            used = row["input_tokens"] + row["output_tokens"]
            time.sleep(5 + 60 * used / args.tokens_per_minute)
    print(json.dumps({"config": report["config"], "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
