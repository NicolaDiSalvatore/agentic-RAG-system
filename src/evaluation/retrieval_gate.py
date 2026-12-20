"""Fail when BM25 retrieval quality drops below the recorded floors.

Indexes the whole GutenQA corpus and runs the production BM25 ranking on the
same 300 labeled questions as the README table. It needs no LLM, embedding
model or Qdrant, so CI runs it on every push. Dense retrieval, the reranker and
answer quality are not covered.

    python -m src.evaluation.retrieval_gate
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, settings

DATA_DIR = PROJECT_ROOT / "data"
FLOORS_PATH = Path(__file__).with_name("retrieval_floors.json")


class _NoDense:
    """Stand in for the dense retriever, whose hits never affect BM25 ranking."""

    def retrieve(self, query: str) -> list:
        return []


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def first_hit_rank(hits: list, passage: str) -> int | None:
    """Return the 1-based rank of the first hit containing the labeled passage."""
    for rank, hit in enumerate(hits, start=1):
        if passage in normalize(hit.node.get_content()):
            return rank
    return None


def summarize(ranks: list[int | None], total: int) -> dict[str, float]:
    found = [rank for rank in ranks if rank is not None]
    return {
        "hit_at_1": round(sum(rank <= 1 for rank in found) / total, 3),
        "hit_at_3": round(sum(rank <= 3 for rank in found) / total, 3),
        "hit_at_8": round(sum(rank <= 8 for rank in found) / total, 3),
        "mrr": round(sum(1 / rank for rank in found) / total, 3),
    }


def load_questions(sample: int, seed: int) -> list[dict]:
    """Return a reproducible sample of labeled questions."""
    rows = pd.read_parquet(DATA_DIR / "questions.parquet").to_dict("records")
    random.Random(seed).shuffle(rows)
    return rows[:sample]


def regressions(scores: dict[str, float], floors: dict[str, float]) -> list[str]:
    """Describe every metric that is below its floor."""
    return [
        f"{name} is {scores[name]:.3f}, below the floor of {floor:.3f}"
        for name, floor in floors.items()
        if scores[name] < floor
    ]


def measure(sample: int, seed: int) -> dict[str, float]:
    """Score the production BM25 ranking over the full corpus."""
    # Imported here so the helpers above stay cheap to import.
    from src.indexing.build_index import _build_nodes
    from src.indexing.retriever import HybridRetriever, build_bm25_retriever

    nodes = _build_nodes(DATA_DIR / "gutenqa_chunks.parquet")
    retriever = HybridRetriever(
        _NoDense(), build_bm25_retriever(nodes), settings.top_k_dense, ranking="bm25"
    )
    rows = load_questions(sample, seed)
    ranks = [
        first_hit_rank(
            retriever.retrieve(str(row["Question"])), normalize(str(row["Chunk Must Contain"]))
        )
        for row in rows
    ]
    return summarize(ranks, len(rows))


def main() -> int:
    argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0]).parse_args()
    config = json.loads(FLOORS_PATH.read_text(encoding="utf-8"))
    scores = measure(config["sample"], config["seed"])
    print(json.dumps({"scores": scores, "floors": config["floors"]}, indent=2))
    failures = regressions(scores, config["floors"])
    for failure in failures:
        print(f"::error::Retrieval regression: {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
