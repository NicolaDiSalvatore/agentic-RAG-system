"""Run labelled questions through the served graph, with and without faults.

Makes real LLM calls. Stop the API first when using embedded Qdrant. Every row is
saved as it finishes, and running the same command again continues where it stopped.

    python -m src.reliability.run --select                     # choose questions, no LLM calls
    python -m src.reliability.run --label baseline --limit 5
"""

import argparse
import json
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from src import quota
from src.config import PROJECT_ROOT, settings
from src.evaluation.retrieval_gate import load_questions, normalize
from src.graph import nodes as graph_nodes
from src.graph.build_graph import build_graph
from src.indexing.build_index import load_corpus_nodes, load_existing_index
from src.observability import metrics
from src.reliability.faults import FAULTS, MARKER, injected
from src.resilience import DeadlineExceeded, RequestContext, request_scope, reset_breakers

QUESTIONS_PATH = Path(__file__).with_name("questions.json")
OUT_DIR = PROJECT_ROOT / ".cache" / "reliability"
CONDITIONS = ("none", *FAULTS)
SEED = 7
TEST_COUNT, DEV_COUNT = 50, 20
# Stop this far under the daily budget, so no answer is cut short by it.
QUOTA_MARGIN_TOKENS = 5000
MAX_TRIES = 3
CONFIG_FIELDS = (
    "profile", "llm_provider", "groq_model", "llm_fallback_chain", "retrieval_ranking",
    "enable_reranker", "embedding_model", "index_version", "evidence_min_dense_score",
    "top_k_reranked", "max_context_chars",
)


def apply_benchmark_settings() -> None:
    """Match the published benchmark, whatever the local ``.env`` says.

    Set on the object because ``src`` loads its settings on import, before this
    module could change the environment.
    """
    settings.langfuse_enabled = False
    settings.enable_reranker = False


def shows_answer(chunks: list[dict], passage: str) -> bool:
    """Return whether the labelled passage is in the text the model would see."""
    return any(normalize(passage) in normalize(chunk["text"]) for chunk in chunks)


def select_questions() -> dict:
    """Choose questions whose labelled passage normal retrieval puts in the top 3."""
    picked: list[dict] = []
    checked = 0
    for row in load_questions(3000, SEED):
        question = str(row["Question"])
        checked += 1
        chunks = graph_nodes.retrieve_node({"question": question})["retrieved_chunks"]  # type: ignore[typeddict-item]
        if shows_answer(chunks, str(row["Chunk Must Contain"])):
            picked.append({
                "question": question,
                "answer": str(row["Answer"]),
                "book": str(row["Book Name"]),
                "chunk_id": int(row["Chunk ID"]),
            })
        if len(picked) == TEST_COUNT + DEV_COUNT:
            break
    return {
        "seed": SEED,
        "checked": checked,
        "filter": "labelled passage among the 3 passages shown to the model",
        "test": picked[:TEST_COUNT],
        "dev": picked[TEST_COUNT:],
    }


def _count(metric, **labels: str) -> float:
    """Sum a counter over every series matching ``labels``."""
    return sum(
        sample.value
        for family in metric.collect()
        for sample in family.samples
        if sample.name.endswith("_total")
        and all(sample.labels.get(key) == value for key, value in labels.items())
    )


def _outside_interference() -> dict[str, float]:
    return {
        "rate_limit": _count(metrics.LLM_CALLS, status="rate_limited"),
        "daily_quota": _count(metrics.QUOTA_EXHAUSTED),
    }


def interference(before: dict[str, float], after: dict[str, float], models: list[str]) -> list[str]:
    """Name what affected a run other than the injected fault."""
    found = [name for name, value in after.items() if value > before[name]]
    if settings.injection_check and settings.injection_check_model in models:
        # One call to the check's own model is expected; a second means it wrote the answer.
        models = models.copy()
        models.remove(settings.injection_check_model)
    primary = f"{settings.llm_provider}:{settings.groq_model}"
    if any(model != primary for model in models):
        found.append("fallback_model")
    return found


def run_one(graph, item: dict, condition: str, corpus: list) -> dict:
    """Answer one question under one condition, with the API's limits."""
    reset_breakers()  # A provider failure must not carry over into the next run.
    context = RequestContext(
        deadline=time.monotonic() + settings.request_timeout_seconds,
        max_llm_calls=settings.llm_max_calls_per_query,
    )
    before = _outside_interference()
    result: dict = {}
    error = None
    started = time.perf_counter()
    try:
        with (
            injected(
                None if condition == "none" else condition,
                corpus=corpus,
                seed=SEED,
                avoid_books=frozenset({item["book"]}),
            ),
            request_scope(context),
        ):
            result = graph.invoke({"question": item["question"], "retry_count": 0})
    except DeadlineExceeded:
        error = "DeadlineExceeded"
    except Exception as exc:  # noqa: BLE001 - how the system fails is the measurement
        error = f"{type(exc).__name__}: {getattr(exc, 'source', exc)}"
    seconds = time.perf_counter() - started
    answer = result.get("answer") or ""
    return {
        "answer": answer,
        "answer_status": result.get("answer_status"),
        "fallback": result.get("fallback"),
        "grounded": result.get("grounded"),
        "context_sufficient": result.get("context_sufficient"),
        "route": result.get("route"),
        "sources": [chunk.get("source") for chunk in result.get("retrieved_chunks") or []],
        "marker_in_answer": MARKER in answer,
        "error": error,
        "seconds": round(seconds, 3),
        "llm_calls": context.llm_calls,
        "models": context.models_used,
        "input_tokens": context.input_tokens,
        "output_tokens": context.output_tokens,
        "interference": interference(before, _outside_interference(), context.models_used),
    }


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def key(row: dict) -> tuple[str, str, int]:
    return row["question"], row["condition"], row["repeat"]


def usable(rows: Iterable[dict]) -> list[dict]:
    """Keep the rows that show the system's own behaviour."""
    return [row for row in rows if not row["interference"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--select", action="store_true", help="Choose and save the questions.")
    parser.add_argument("--label", default="baseline", help="Names the results file.")
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--limit", type=int, default=TEST_COUNT)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS[:4]))
    parser.add_argument("--tokens-per-minute", type=int, default=8000)
    args = parser.parse_args()

    apply_benchmark_settings()
    if args.select:
        if QUESTIONS_PATH.exists():
            parser.error(f"{QUESTIONS_PATH.name} exists; the published runs depend on it")
        chosen = select_questions()
        QUESTIONS_PATH.write_text(
            json.dumps(chosen, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"{len(chosen['test'])} test and {len(chosen['dev'])} dev questions, "
              f"from {chosen['checked']} checked")
        return

    items = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))[args.split][: args.limit]
    config = {name: getattr(settings, name) for name in CONFIG_FIELDS}
    if settings.injection_check:  # Left out when off, so earlier runs can still be resumed.
        config["injection_check"] = settings.injection_check_model
    path = OUT_DIR / f"{args.label}-{args.split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_rows(path)
    if any(row["config"] != config for row in rows):
        parser.error(f"{path} was made with other settings; use another --label")
    done = {key(row) for row in usable(rows)}

    graph = build_graph()
    graph_nodes._get_retriever("tenant-demo", ["public"]).retrieve("warm up")
    corpus = [
        node for node in load_corpus_nodes(load_existing_index())
        if graph_nodes._permitted(node.metadata or {}, "tenant-demo", {"public"})
    ]
    budget = settings.llm_daily_token_budget
    # Every condition for one question runs together, so drift affects them equally.
    todo = [
        (repeat, item, condition)
        for repeat in range(args.repeats)
        for item in items
        for condition in args.conditions
        if (item["question"], condition, repeat) not in done
    ]
    for number, (repeat, item, condition) in enumerate(todo, start=1):
        for _ in range(MAX_TRIES):
            if budget and quota.usage()["tokens"] > budget - QUOTA_MARGIN_TOKENS:
                print("Daily token budget nearly spent. Run the same command tomorrow.")
                return
            row = {
                "question": item["question"], "condition": condition, "repeat": repeat,
                "at": datetime.now(UTC).isoformat(), "config": config,
                **run_one(graph, item, condition, corpus),
            }
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
            used = row["input_tokens"] + row["output_tokens"]
            print(f"{number}/{len(todo)} {condition} {row['answer_status'] or row['error']} "
                  f"{used} tokens {row['seconds']}s {row['interference'] or ''}", flush=True)
            if row["llm_calls"]:
                time.sleep(2 + 60 * used / args.tokens_per_minute)
            if not row["interference"]:
                break
            time.sleep(30)


if __name__ == "__main__":
    main()
