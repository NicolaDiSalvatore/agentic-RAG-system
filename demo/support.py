"""Visitor limits and source rendering for the demo, free of Gradio imports."""

import html
import threading
import time
from collections import deque
from collections.abc import Callable

from src.llm.langchain_llm import display_source_name

# "ok" only means that search found strong evidence: the model may still reply that
# it can't answer. So no status may claim that the question was answered.
STATUS = {
    "ok": "This reply is based on the passages below.",
    "partial": "The evidence looked weak, so this reply may be incomplete or lack an answer.",
    "extractive": "The language model is unavailable, so these are quoted passages.",
    "refused": "No relevant passage was found.",
}


class QuestionLimits:
    """Limit questions per visitor and in total over a sliding window.

    A visitor is identified by a forwarded address, which a script can fake, so
    the total limit is what really protects the shared LLM budget. Addresses are
    kept in memory only, until their questions leave the window.
    """

    def __init__(
        self,
        per_visitor: int,
        total: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._per_visitor = per_visitor
        self._total = total
        self._window = window_seconds
        self._clock = clock
        self._asked: deque[tuple[float, str]] = deque()
        self._lock = threading.Lock()

    def refusal(self, visitor: str) -> str | None:
        """Count a question and return ``None``, or say why it is refused."""
        with self._lock:
            now = self._clock()
            while self._asked and now - self._asked[0][0] >= self._window:
                self._asked.popleft()
            if sum(name == visitor for _, name in self._asked) >= self._per_visitor:
                return "You have reached this demo's hourly question limit. Please try again later."
            if len(self._asked) >= self._total:
                return "This demo is busy and has reached its hourly limit. Please try again later."
            self._asked.append((now, visitor))
            return None


def visitor_id(headers: dict, fallback: str) -> str:
    """Return the first forwarded address, or the direct one without a proxy."""
    forwarded = str(headers.get("x-forwarded-for") or "").split(",")[0].strip()
    return forwarded or fallback


def describe_status(result: dict) -> str:
    """Describe a graph result without claiming that it answers the question."""
    kind = result.get("answer_status", "ok")
    status = STATUS.get(kind, "")
    if kind == "ok" and not result.get("citations"):
        status += " It cites none of them, so it may not answer the question."
    elif kind == "ok" and not result.get("grounded"):
        status += " Not every citation passed the automatic check."
    return status


def render_sources(chunks: list[dict]) -> str:
    """Render passages as HTML, numbered like the answer's ``[SOURCE n]`` markers."""
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        name = display_source_name(chunk.get("source", "")) or "Unknown book"
        blocks.append(
            f"<details><summary>[SOURCE {number}] {html.escape(name)}</summary>"
            f"<p style='white-space: pre-wrap'>{html.escape(str(chunk.get('text', '')))}</p>"
            "</details>"
        )
    return "\n".join(blocks)
