"""Public Gradio demo, built to run on a free Hugging Face ZeroGPU Space.

Locally, from the repository root: ``python -m demo.app``. The Groq key comes from
the environment (a Space secret) or the local ``.env``; it is never shown.
"""

import logging
import os
import time

# Set before src.config is imported. Visitors' questions must never be traced.
os.environ["LANGFUSE_ENABLED"] = "false"
os.environ["ENABLE_RERANKER"] = "false"
os.environ.setdefault("EMBEDDING_LOCAL_FILES_ONLY", "false")

import spaces  # noqa: E402 - must be imported before torch

import gradio as gr  # noqa: E402
import torch  # noqa: E402
import truststore  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from demo.support import (  # noqa: E402
    QuestionLimits,
    book_list,
    describe_status,
    render_sources,
    visitor_id,
)
from src.config import PROJECT_ROOT, get_embed_model, settings  # noqa: E402
from src.graph.build_graph import build_graph  # noqa: E402
from src.graph.nodes import _get_retriever  # noqa: E402
from src.indexing.build_index import (  # noqa: E402
    index_is_ready,
    load_corpus_nodes,
    load_existing_index,
)
from src.llm.langchain_llm import _call_within  # noqa: E402
from src.resilience import DeadlineExceeded, RequestContext, request_scope  # noqa: E402

logger = logging.getLogger("rag.demo")

GPU_WAIT_SECONDS = 8.0
TENANT, ROLES = "tenant-demo", ["public"]
EXAMPLES = [
    "What did Alice find behind the low curtain in the hall?",
    "What comparison is made between Lima and Venice?",
    "What does Tom Sawyer call robbers who stop stages and carriages on the road?",
]

truststore.inject_into_ssl()
limits = QuestionLimits(
    per_visitor=int(os.getenv("DEMO_QUESTIONS_PER_VISITOR", "10")),
    total=int(os.getenv("DEMO_QUESTIONS_TOTAL", "30")),
    window_seconds=3600,
)

if not index_is_ready():
    # Laid out like .cache; made by demo/build_space.py.
    snapshot_download(
        os.environ["INDEX_REPO"], repo_type="dataset", local_dir=PROJECT_ROOT / ".cache"
    )
_get_retriever(TENANT, ROLES).retrieve("warm up")
# Read from the index itself, so the page lists exactly what can be searched.
BOOKS = {node.metadata.get("file_name", "") for node in load_corpus_nodes(load_existing_index())}
graph = build_graph()

_gpu_model = (
    SentenceTransformer(settings.embedding_model, device="cuda")
    if torch.cuda.is_available()
    else None
)


@spaces.GPU(duration=5)
def embed_on_gpu(text: str) -> list[float]:
    """Embed one query on the GPU that ZeroGPU lends for this call."""
    assert _gpu_model is not None
    return _gpu_model.encode(text, normalize_embeddings=True).tolist()


def _use_gpu_for_queries() -> None:
    """Embed queries on the GPU, or on the CPU if no GPU is free in time."""
    model = get_embed_model()
    embed_on_cpu = model._get_query_embedding

    def embed(query: str) -> list[float]:
        try:
            return _call_within(GPU_WAIT_SECONDS, lambda: embed_on_gpu(query))
        except Exception as exc:
            logger.warning("Embedding on the CPU: %s", type(exc).__name__)
            return embed_on_cpu(query)

    # A pydantic model rejects normal assignment of an undeclared attribute.
    object.__setattr__(model, "_get_query_embedding", embed)


if _gpu_model is not None:
    _use_gpu_for_queries()


def ask(question: str, request: gr.Request) -> tuple[str, str, str]:
    """Return the answer, its status and its sources."""
    question = (question or "").strip()
    if not question:
        return "", "Please enter a question.", ""
    if len(question) > settings.max_question_chars:
        return "", f"Please use at most {settings.max_question_chars} characters.", ""
    client = request.client.host if request and request.client else "unknown"
    refusal = limits.refusal(visitor_id(dict(request.headers) if request else {}, client))
    if refusal:
        return "", refusal, ""

    context = RequestContext(
        deadline=time.monotonic() + settings.request_timeout_seconds,
        max_llm_calls=settings.llm_max_calls_per_query,
    )
    try:
        with request_scope(context):
            result = graph.invoke(
                {"question": question, "retry_count": 0, "tenant_id": TENANT, "roles": ROLES}
            )
    except DeadlineExceeded:
        return "", "This question took too long. Please try again.", ""
    except Exception as exc:
        # The type only: a message could hold request details.
        logger.error("Question failed: %s", type(exc).__name__)
        return "", "Something went wrong. Please try again later.", ""
    answer = result.get("answer", "")
    sources = render_sources(result.get("retrieved_chunks") or [], answer)
    return answer, describe_status(result), sources


# Opens the book list when the book count in the introduction is clicked. Without this
# script the link would only scroll to the closed list.
OPEN_BOOKS_JS = """
() => document.addEventListener("click", (event) => {
    if (!event.target.closest('a[href$="#books"]')) return;
    event.preventDefault();
    const list = document.getElementById("books");
    const toggle = list.querySelector("button.label-wrap");
    if (!toggle.classList.contains("open")) toggle.click();
    // Wait for the list to expand, or the page is still too short to scroll to it.
    setTimeout(() => list.scrollIntoView({behavior: "smooth", block: "start"}), 100);
})
"""

with gr.Blocks(title="Ask classic books", analytics_enabled=False, js=OPEN_BOOKS_JS) as demo:
    gr.Markdown(
        "# Ask classic books\n"
        f"Answers come only from passages of [{len(BOOKS)} Project Gutenberg books](#books), "
        "with citations. "
        "Questions are sent to Groq to write the answer, so don't enter personal information. "
        "[Source code](https://github.com/NicolaDiSalvatore/agentic-RAG-system)"
    )
    box = gr.Textbox(label="Question", max_length=settings.max_question_chars, autofocus=True)
    button = gr.Button("Ask", variant="primary")
    status = gr.Markdown()
    answer = gr.Textbox(label="Answer", lines=6, interactive=False, show_copy_button=True)
    sources = gr.HTML(label="Passages")
    gr.Examples(EXAMPLES, inputs=box)
    with gr.Accordion("Which books can I ask about?", open=False, elem_id="books"):
        gr.Markdown("Questions about a specific event or detail work best.\n\n" + book_list(BOOKS))
    # One event, hidden from the public API, so scripts get no ready-made endpoint.
    gr.on(
        [button.click, box.submit], ask, inputs=box, outputs=[answer, status, sources],
        api_name=False, concurrency_limit=1,
    )

demo.queue(max_size=10)

if __name__ == "__main__":
    demo.launch(show_api=False, show_error=False, share=False, ssr_mode=False,
                blocked_paths=[str(PROJECT_ROOT / ".env")])
