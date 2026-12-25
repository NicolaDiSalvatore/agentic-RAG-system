"""Tests for the demo's limits, rendering and packaging. Gradio is not needed."""

import pickle
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from demo import build_space
from demo.support import (
    STATUS,
    QuestionLimits,
    book_list,
    describe_status,
    render_sources,
    visitor_id,
)


def test_limits_apply_per_visitor_and_in_total_then_expire():
    now = [0.0]
    limits = QuestionLimits(per_visitor=2, total=3, window_seconds=60, clock=lambda: now[0])
    assert limits.refusal("a") is None
    assert limits.refusal("a") is None
    assert "your" in limits.refusal("a") or "You" in limits.refusal("a")
    assert limits.refusal("b") is None
    assert "busy" in limits.refusal("c")
    now[0] = 60.0
    assert limits.refusal("a") is None


def test_visitor_is_the_first_forwarded_address():
    assert visitor_id({"x-forwarded-for": "1.2.3.4, 10.0.0.1"}, "proxy") == "1.2.3.4"
    assert visitor_id({}, "direct") == "direct"


def test_status_never_claims_an_answer():
    # The model can reply "I can't answer" with status "ok", with or without citations.
    assert not any("answered" in text.lower() for text in STATUS.values())
    uncited = describe_status({"answer_status": "ok", "citations": [], "grounded": False})
    assert "may not answer" in uncited
    cited = {"answer_status": "ok", "citations": [{"chunk_id": "1"}]}
    assert describe_status({**cited, "grounded": True}) == STATUS["ok"]
    assert "Not every citation" in describe_status({**cited, "grounded": False})


def test_sources_are_escaped_and_numbered():
    page = render_sources(
        [{"source": "A_-_B", "text": "<script>x</script>"}, {"source": "", "text": "y"}],
        "Both [SOURCE 1] [SOURCE 2].",
    )
    assert "not cited" not in page
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert page.index("[SOURCE 1]") < page.index("[SOURCE 2] Unknown book")


def test_cited_sources_come_first_and_keep_their_numbers():
    chunks = [{"source": name, "text": name} for name in ("One", "Two", "Three")]
    page = render_sources(chunks, "It was a door [SOURCE 3].")
    order = ["[SOURCE 3]", "not cited (2)", "[SOURCE 1]", "[SOURCE 2]"]
    assert [page.index(text) for text in order] == sorted(page.index(text) for text in order)
    # Numbers in an answer's footer are not citations.
    uncited = render_sources(chunks, "I can't answer that.\n\nSources:\n[1] One")
    assert uncited.index("not cited (3)") < uncited.index("[SOURCE 1]")
    assert render_sources([], "") == ""


def test_book_list_has_each_book_once_sorted_by_title():
    names = ["The_Prince_-_N", "Emma_-_Jane_Austen", "A_Tale_-_D", "Emma_-_Jane_Austen", ""]
    assert book_list(names) == "- Emma - Jane Austen\n- The Prince - N\n- A Tale - D"


def test_removed_books_leave_no_text_in_the_index(tmp_path):
    path = tmp_path / "storage.sqlite"
    with closing(sqlite3.connect(path)) as database:
        database.execute("CREATE TABLE points (id TEXT PRIMARY KEY, point BLOB)")
        for number, book in enumerate(["Keep", "Drop", "Drop"]):
            payload = {"file_name": book, "text": f"text of {book}"}
            row = (str(number), pickle.dumps(SimpleNamespace(payload=payload)))
            database.execute("INSERT INTO points VALUES (?, ?)", row)
        database.commit()
    assert build_space.remove_books(path, {"Drop"}) == 1
    assert b"text of Keep" in path.read_bytes() and b"text of Drop" not in path.read_bytes()
    with pytest.raises(SystemExit, match="Drop"):
        build_space.remove_books(path, {"Drop"})


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    for name in build_space.APP_FILES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("ok", encoding="utf-8")
    for name in ("src/config.py", "src/api/main.py", "src/evaluation/run_eval.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("ok", encoding="utf-8")
    (root / ".env").write_text("GROQ_API_KEY=anything", encoding="utf-8")
    (root / "src" / ".env").write_text("GROQ_API_KEY=anything", encoding="utf-8")
    return root


def test_space_never_contains_the_env_file(project, tmp_path):
    target = tmp_path / "app"
    build_space.build_app(project, target)
    names = {path.relative_to(target).as_posix() for path in target.rglob("*") if path.is_file()}
    assert names == {*build_space.APP_FILES.values(), "src/config.py"}


@pytest.mark.parametrize("prefix", ["gsk_", "hf_", "sk-lf-", "pk-lf-", "sk-"])
def test_space_is_refused_when_a_file_holds_a_key(project, tmp_path, prefix):
    (project / "src" / "config.py").write_text(f'KEY = "{prefix}{"a1" * 12}"', encoding="utf-8")
    with pytest.raises(SystemExit, match="src/config.py"):
        build_space.build_app(project, tmp_path / "app")
    assert not (tmp_path / "app").exists()
