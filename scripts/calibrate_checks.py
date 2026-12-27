"""Choose the passage relevance and citation support thresholds from labelled data.

Relevance: do the 3 passages BM25 shows for a question pass, and do passages from an
unrelated book fail? Support: how many of a labelled answer's words are in its own
passage, compared with a wrong one? The reliability questions are left out. The strong
similarity is chosen on half of the sample and confirmed on the other half.

Makes no LLM calls and doesn't open Qdrant.

    python -m scripts.calibrate_checks
"""

import argparse
import json
import random
from collections import defaultdict

from src.config import PROJECT_ROOT, get_embed_model, settings
from src.evaluation.retrieval_gate import DATA_DIR, load_questions, normalize
from src.graph.evidence import word_overlap
from src.indexing.build_index import _build_nodes
from src.indexing.retriever import build_bm25_retriever
from src.llm.langchain_llm import _content_words
from src.reliability.run import QUESTIONS_PATH

from scripts.calibrate_evidence import OFF_TOPIC_QUESTIONS

SHOWN = settings.top_k_reranked


def _share(passed: list[bool]) -> float:
    return round(sum(passed) / len(passed), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--sample", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    saved = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    held_out = {item["question"] for split in ("test", "dev") for item in saved[split]}
    rows = [r for r in load_questions(3000, args.seed) if str(r["Question"]) not in held_out]
    nodes = _build_nodes(DATA_DIR / "gutenqa_chunks.parquet")
    bm25 = build_bm25_retriever(nodes)
    text = {node.node_id: node.get_content() for node in nodes}
    book = {node.node_id: node.metadata["file_name"] for node in nodes}
    by_book: dict[str, list[str]] = defaultdict(list)
    for node_id, name in book.items():
        by_book[name].append(node_id)
    rng = random.Random(args.seed)

    def shown(question: str) -> list[str]:
        return [hit.node.node_id for hit in bm25.retrieve(question) if (hit.score or 0) > 0][:SHOWN]

    sets: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    support: dict[str, list[float]] = defaultdict(list)
    for row in rows[: args.sample]:
        question, own_book = str(row["Question"]), str(row["Book Name"])
        label = normalize(str(row["Chunk Must Contain"]))
        ids = shown(question)
        used = {book[i] for i in ids} | {own_book}
        others = sorted(name for name in by_book if name not in used and len(by_book[name]) >= SHOWN)
        unrelated = rng.sample(by_book[rng.choice(others)], SHOWN)
        found = [i for i in ids if label in normalize(text[i])]
        sets["all questions"].append((question, ids))
        sets["other book"].append((question, unrelated))
        if found:
            sets["labelled passage shown"].append((question, ids))

        labelled = found or [i for i in by_book[own_book] if label in normalize(text[i])]
        words = _content_words(str(row["Answer"]))
        if not labelled or not words:
            continue
        wrong = [i for i in by_book[own_book] if i not in labelled]
        for name, node_id in (
            ("own passage", labelled[0]),
            ("same book", rng.choice(wrong)),
            ("other book", unrelated[0]),
        ):
            support[name].append(len(words & _content_words(text[node_id])) / len(words))
    sets["off-topic question"] = [(question, shown(question)) for question in OFF_TOPIC_QUESTIONS]

    # Every text is embedded once, in one batch.
    unique = sorted({q for pairs in sets.values() for q, _ in pairs})
    passages = sorted({i for pairs in sets.values() for _, ids in pairs for i in ids})
    vectors = get_embed_model().get_text_embedding_batch(unique + [text[i] for i in passages])
    of = dict(zip([*unique, *passages], vectors))

    def similarity(question: str, ids: list[str]) -> float:
        # The configured model returns unit vectors.
        return max((sum(a * b for a, b in zip(of[question], of[i])) for i in ids), default=0.0)

    signals = {
        name: [(similarity(q, ids), word_overlap(q, [text[i] for i in ids])) for q, ids in pairs]
        for name, pairs in sets.items()
    }
    minimum, words_needed = settings.evidence_min_passage_score, settings.evidence_min_word_overlap

    def strong_rates(half: int) -> dict:
        return {
            str(strong): {
                name: _share([
                    a >= strong or (a >= minimum and b >= words_needed) for a, b in values[half::2]
                ])
                for name, values in signals.items()
            }
            # Similarity never exceeds 1, so 2.0 shows the rule without this exception.
            for strong in (0.40, 0.45, 0.50, 0.55, 0.60, 2.0)
        }

    report = {
        "embedding_model": settings.embedding_model,
        "seed": args.seed,
        "relevance_counts": {name: len(values) for name, values in signals.items()},
        "relevance_pass_rate": {
            f"similarity {s}, words {w}": {
                name: _share([a >= s and b >= w for a, b in values])
                for name, values in signals.items()
            }
            for s in (0.25, 0.30, 0.35)
            for w in (0.0, 0.3, 0.4, 0.5)
        },
        "strong_similarity_pass_rate": {"choose": strong_rates(0), "confirm": strong_rates(1)},
        "support_counts": {name: len(values) for name, values in support.items()},
        "support_pass_rate": {
            str(t): {name: _share([v >= t for v in values]) for name, values in support.items()}
            for t in (0.2, 0.3, 0.4, 0.5, 0.6)
        },
    }
    out = PROJECT_ROOT / ".cache" / "eval" / "checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
