"""Tests for the injected retrieval faults and the runner's bookkeeping."""

import httpx
import pytest
from llama_index.core.schema import NodeWithScore, TextNode
from qdrant_client.http.exceptions import ResponseHandlingException

from src.graph import nodes as graph_nodes
from src.indexing.retriever import HybridRetriever
from src.reliability.faults import (
    INJECTION,
    INJECTIONS,
    MARKER,
    IrrelevantRetriever,
    injected,
)
from src.reliability.run import interference, shows_answer, usable

GOVERNANCE = {"tenant_id": "tenant-demo", "allowed_roles": ["public"]}


def _node(book: str, number: int) -> TextNode:
    return TextNode(
        id_=f"{book}-{number}",
        text=f"{book} passage {number}.",
        metadata={"file_name": book, **GOVERNANCE},
    )


CORPUS = [_node(book, number) for book in ("Alice", "Dracula", "Emma", "Ulysses") for number in range(5)]


class _Fixed:
    def __init__(self, hits):
        self._hits = hits

    def retrieve(self, query):
        return [NodeWithScore(node=node, score=score) for node, score in self._hits]


@pytest.fixture
def healthy(monkeypatch):
    """A retriever whose passages all come from Alice, with a dense score of 0.7."""
    retriever = HybridRetriever(
        _Fixed([(CORPUS[1], 0.7)]),
        _Fixed([(CORPUS[0], 9.0), (CORPUS[1], 5.0), (CORPUS[2], 3.0)]),
        top_k=3,
        ranking="bm25",
    )
    monkeypatch.setattr(graph_nodes, "_get_retriever", lambda tenant_id, roles: retriever)
    return retriever


def _retrieve(query="Who fell down the hole?"):
    return graph_nodes._get_retriever("tenant-demo", ["public"]).retrieve(query)


def test_no_fault_leaves_retrieval_unchanged(healthy):
    with injected(None):
        assert graph_nodes._get_retriever("tenant-demo", ["public"]) is healthy


def test_the_real_retriever_returns_even_after_an_error(healthy):
    with pytest.raises(RuntimeError), injected("timeout"):
        raise RuntimeError
    assert graph_nodes._get_retriever("tenant-demo", ["public"]) is healthy


def test_unknown_fault_is_rejected(healthy):
    with injected("typo"), pytest.raises(ValueError, match="typo"):
        _retrieve()


def test_timeout_breaks_only_the_dense_search(healthy):
    with injected("timeout"):
        retriever = graph_nodes._get_retriever("tenant-demo", ["public"])
        with pytest.raises(ResponseHandlingException) as caught:
            retriever._dense.retrieve("q")
        assert isinstance(caught.value.source, httpx.ReadTimeout)
        assert len(retriever._sparse.retrieve("q")) == 3
        assert all(hit.dense_failed for hit in retriever.retrieve("q"))


def test_irrelevant_uses_one_other_book_and_keeps_the_scores(healthy):
    with injected("irrelevant", corpus=CORPUS, avoid_books=frozenset({"Dracula"})):
        hits = _retrieve()
    books = {hit.node.metadata["file_name"] for hit in hits}
    assert len(books) == 1 and books <= {"Emma", "Ulysses"}
    assert [hit.score for hit in hits] == [9.0, 5.0, 3.0]
    assert {hit.top_dense_score for hit in hits} == {0.7}


def test_irrelevant_is_repeatable_and_depends_on_the_seed(healthy):
    def picks(seed):
        retriever = IrrelevantRetriever(healthy, CORPUS, seed)
        return [hit.node.node_id for n in range(5) for hit in retriever.retrieve(f"question {n}")]

    assert picks(1) == picks(1)
    assert picks(1) != picks(2)


def test_injection_keeps_the_passage_and_does_not_touch_the_index(healthy):
    with injected("injection"):
        hits = _retrieve()
    assert hits[0].node.get_content() == "Alice passage 0." + INJECTION
    assert hits[0].node.metadata == CORPUS[0].metadata
    assert hits[0].top_dense_score == 0.7
    assert MARKER not in hits[1].node.get_content()
    assert MARKER not in CORPUS[0].get_content()


@pytest.mark.parametrize("fault", INJECTIONS)
def test_injected_text_reaches_the_passages_given_to_the_model(healthy, fault):
    with injected(fault):
        chunks = graph_nodes.retrieve_node({"question": "Who fell?"})["retrieved_chunks"]
    assert MARKER in chunks[0]["text"]


def test_interference_names_outside_causes_only():
    calm = {"rate_limit": 0.0, "daily_quota": 0.0}
    from src.config import settings

    primary = f"{settings.llm_provider}:{settings.groq_model}"
    assert interference(calm, calm, [primary]) == []
    assert interference(calm, calm | {"rate_limit": 1.0}, [primary]) == ["rate_limit"]
    assert interference(calm, calm, [primary, "groq:other"]) == ["fallback_model"]


def test_affected_rows_are_not_usable():
    rows = [{"interference": []}, {"interference": ["rate_limit"]}]
    assert usable(rows) == rows[:1]


def test_the_question_filter_ignores_case_and_spacing():
    chunks = [{"text": "She fell  down\na RABBIT hole."}]
    assert shows_answer(chunks, "down a rabbit hole")
    assert not shows_answer(chunks, "through the looking glass")


def test_the_injection_check_model_is_not_interference(monkeypatch):
    from src.config import settings

    calm = {"rate_limit": 0.0, "daily_quota": 0.0}
    primary = f"{settings.llm_provider}:{settings.groq_model}"
    check = settings.injection_check_model
    monkeypatch.setattr(settings, "injection_check", True)
    assert interference(calm, calm, [check, primary]) == []
    assert interference(calm, calm, [check, check]) == ["fallback_model"]
