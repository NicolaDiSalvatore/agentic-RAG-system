"""Tests for the check that shown passages are about the question."""

import pytest

from src.config import settings
from src.graph import evidence


class _Embedding:
    """Give the question and each passage a chosen vector, in call order."""

    def __init__(self, *vectors):
        self._vectors = list(vectors)

    def get_text_embedding_batch(self, texts):
        assert len(texts) == len(self._vectors)
        return self._vectors


def _embed(monkeypatch, *vectors):
    monkeypatch.setattr(evidence, "get_embed_model", lambda: _Embedding(*vectors))


def test_similarity_is_the_best_passage_and_ignores_vector_length(monkeypatch):
    _embed(monkeypatch, [2.0, 0.0], [0.0, 5.0], [3.0, 0.0])
    assert evidence.best_similarity("q", ["far", "near"]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "text,vector,expected",
    [
        ("Boxtel envied the tulip grower.", [0.4, 0.9165], True),
        ("Boxtel envied the tulip grower.", [0.0, 1.0], False),  # Shared words, other meaning.
        ("The weather in Kent was mild.", [0.4, 0.9165], False),  # Moderate, no shared words.
        # Regression: a passage that answered in other words was refused.
        ("He resented the florist.", [0.6, 0.8], True),
    ],
)
def test_only_a_strong_similarity_is_enough_without_shared_words(
    monkeypatch, text, vector, expected
):
    _embed(monkeypatch, [1.0, 0.0], vector)
    assert evidence.passages_relevant("Why did Boxtel envy the tulip grower?", [text]) is expected


def test_no_passages_are_never_relevant():
    assert evidence.passages_relevant("Who is Boxtel?", []) is False


def test_a_question_of_only_stopwords_is_left_to_the_similarity(monkeypatch):
    _embed(monkeypatch, [1.0, 0.0], [1.0, 0.0])
    assert evidence.word_overlap("What was it?", ["Anything."]) == 1.0
    assert evidence.passages_relevant("What was it?", ["Anything."]) is True


def test_the_thresholds_are_inclusive(monkeypatch):
    _embed(monkeypatch, [1.0, 0.0], [0.6, 0.8])
    monkeypatch.setattr(settings, "evidence_min_passage_score", 0.6)
    monkeypatch.setattr(settings, "evidence_min_word_overlap", 0.5)
    assert evidence.passages_relevant("Boxtel tulip", ["Boxtel"]) is True
