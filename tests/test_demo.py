"""Tests for the demo's limits, rendering and packaging. Gradio is not needed."""

import pytest

from demo import build_space
from demo.support import STATUS, QuestionLimits, describe_status, render_sources, visitor_id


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
        [{"source": "A_-_B", "text": "<script>x</script>"}, {"source": "", "text": "y"}]
    )
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert page.index("[SOURCE 1]") < page.index("[SOURCE 2] Unknown book")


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
