"""Tests for the CI retrieval gate. The full-corpus run is its own CI step."""

import json

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from src.evaluation import retrieval_gate as gate


def test_first_hit_rank_ignores_case_and_whitespace():
    hits = [NodeWithScore(node=TextNode(text=text)) for text in ("other", "The  Reform\nClub")]
    assert gate.first_hit_rank(hits, gate.normalize("the reform club")) == 2
    assert gate.first_hit_rank(hits, "missing") is None


def test_summarize_counts_misses():
    assert gate.summarize([1, 2, None, 4], 4) == {
        "hit_at_1": 0.25,
        "hit_at_3": 0.5,
        "hit_at_8": 0.75,
        "mrr": 0.438,
    }


@pytest.mark.parametrize("drop,expected", [(0.0, 0), (0.001, 1)])
def test_gate_fails_only_below_a_floor(monkeypatch, capsys, drop, expected):
    floors = json.loads(gate.FLOORS_PATH.read_text(encoding="utf-8"))["floors"]
    scores = floors | {"hit_at_1": floors["hit_at_1"] - drop}
    monkeypatch.setattr(gate, "measure", lambda sample, seed: scores)
    monkeypatch.setattr("sys.argv", ["retrieval_gate"])
    assert gate.main() == expected
    assert ("::error::" in capsys.readouterr().out) == bool(expected)
