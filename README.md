# Agentic RAG System

LLMs can give confident answers with no evidence behind them, so this system answers
questions over a large document collection using only retrieved passages, with citations
you can check.

**[Try the live demo](https://huggingface.co/spaces/NicolaDiSalvatore/ask-classic-books)**: ask questions about [99 classic books](./docs/books.md).
The first visit after a quiet spell can take a minute or more to load.

- **Cited answers:** checks citations against the retrieved passages and reports the result in a `grounded` field
- **Evidence grading:** scores the evidence before answering. Weak evidence leads to a retry or a partial answer that names the gaps, and finding no permitted passage leads to a refusal
- **Adaptive routing:** uses one LLM call for simple questions and splits complex ones into sub-questions.
- **Measured retrieval:** combines BM25 ranking (correct passage in the top 3 for 68.3% of 300 test questions) with dense vector scoring, and a CI gate catches BM25 regressions
- **Resilience and cost control:** has fallback models, circuit breakers and a daily token budget, and quotes passages directly if no LLM is available
- **Production-style serving:** includes a FastAPI service, Docker setup, Prometheus metrics, optional Langfuse tracing and a live demo

The test corpus is the GutenQA dataset (36,917 passages from Gutenberg books). Built with
LlamaIndex, LangChain, LangGraph, FastAPI and Qdrant.

![A question about Alice in Wonderland gets an answer with its source, and the source passage is opened](./assets/demo.gif)


## Architecture

```mermaid
flowchart LR
    Client -->|POST /query| API[FastAPI]
    Prom[Prometheus] -->|GET /metrics| API
    API --> Graph[LangGraph workflow]
    Graph --> Retriever[Retriever]
    Retriever -->|evidence score| Qdrant[(Qdrant<br/>dense vectors)]
    Retriever -->|ranking| BM25[BM25<br/>in process]
    Graph --> LLM[LLM layer<br/>fallbacks, breakers, daily budget]
    LLM --> Groq[Groq, OpenAI-compatible<br/>or Ollama]
    Ingest[scripts.ingest] --> Qdrant
```

## How a question is answered

```mermaid
flowchart TD
    A[User Question] --> B[route<br/>rules, no LLM]
    B -->|simple| F[retrieve<br/>BM25 ranking, dense score]
    B -->|complex| J[decompose]
    J --> F
    F --> G[grade<br/>evidence score, no LLM]
    G -->|covered| H[generate]
    G -->|weak, simple, not yet escalated| K[escalate<br/>decompose once]
    K --> F
    G -->|weak, retries left| F
    G -->|weak, retries used| L[generate partial answer<br/>naming the gaps]
```

Each query runs both BM25 and a dense vector search. On the default `laptop` profile BM25
orders the passages, while the dense similarity score decides whether the evidence is
strong enough. The `server` profile fuses the two lists with Reciprocal Rank Fusion and
adds a reranker. Citations are checked against the retrieved passages, and the `grounded`
field in the response reports the result.

BM25 is the default because it won on 300 labeled questions with `all-MiniLM-L6-v2`:

| Method | Correct passage first | In top 3 | In top 8 |
|---|---|---|---|
| BM25 only | 55.0% | 68.3% | 74.7% |
| Hybrid RRF | 35.0% | 61.7% | 74.7% |
| Hybrid RRF + reranker | 59.3% | 68.3% | 74.7% |
| Dense only | 28.3% | 39.3% | 48.3% |

A simple question uses one LLM call. A comparison, or a simple question escalated after
weak evidence, uses two. Provider retries can add attempts, up to six per query. If no
LLM is available or the daily budget is spent, the service quotes the retrieved passages
with citations. If no permitted passage is found, it refuses to answer.

## Latency and cost

Measured on 2026-12-20 with 20 GutenQA questions, run one at a time on a laptop (Ryzen 7
5825U, 16 GB RAM, no GPU) with the default `laptop` profile, embedded Qdrant and
`openai/gpt-oss-120b` on Groq:

| Starting route | Answered | Median latency | Slowest answer | Mean tokens (in + out) | Cost per 1,000 answers |
|---|---|---|---|---|---|
| Simple (one LLM call) | 10 of 10 | 2.4 s | 4.0 s | 1,559 + 170 | $0.64 |
| Complex (two LLM calls) | 9 of 10 | 4.7 s | 5.3 s | 1,908 + 618 | $1.07 |

One complex question timed out after 48.6 s because both LLM attempts hung. It counts in the
median latency but not in the tokens or cost. In the answered queries, retrieval took
about two thirds of the time.

Cost is the equivalent at [Groq's list prices](https://console.groq.com/docs/models) on that
date ($0.33 in and $0.71 out per million tokens), without the cached-input discount.
Latency excludes index loading and HTTP overhead. Twenty questions are too few for a
reliable p95 or failure rate.

## Quick start

Requires Python 3.12+. Download `GutenQA.parquet`, `gutenqa_chunks.parquet` and
`questions.parquet` from HuggingFace into `data/`, then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env    # add GROQ_API_KEY
```

Set `EMBEDDING_LOCAL_FILES_ONLY=false` in `.env` for the first ingest so the embedding
model can download, then set it back to `true`.

```bash
python -m scripts.ingest --path data/gutenqa_chunks.parquet
python -m scripts.ask "What did Alice find behind the low curtain in the hall?"
```

To serve the API (stop other processes first, since only one can open the local index):

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question":"What did Alice find behind the low curtain in the hall?"}'
```

`POST /query` returns `answer`, `route`, `grounded`, `citations`, `index_version`,
`answer_status` and `fallback`. `GET /health/ready` returns 200 once the index is ready.

In Windows `cmd`, put the request on one line and escape the JSON quotes. The
`Invoke-RestMethod` commands in [docs/running.md](./docs/running.md) only work in PowerShell.

```bat
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" -d "{\"question\": \"What did Alice find behind the low curtain in the hall?\"}"
```

To run with Docker instead:

```bash
docker compose up -d qdrant
EMBEDDING_LOCAL_FILES_ONLY=false docker compose run --rm ingest
docker compose up -d api
```

## Web demo

[demo/app.py](./demo/app.py) is a small Gradio page over the same pipeline, running on a free
[Hugging Face ZeroGPU Space](https://huggingface.co/spaces/NicolaDiSalvatore/ask-classic-books). It needs its own environment, because Gradio's dependencies
conflict with the API's:

```bash
python -m venv .venv-demo && source .venv-demo/bin/activate
pip install gradio==5.50.0 -r demo/requirements.txt
python -m demo.app
```

Stop the API first, since only one process can open the local index. The demo allows 10
questions an hour per visitor and 30 in total (`DEMO_QUESTIONS_PER_VISITOR` and
`DEMO_QUESTIONS_TOTAL`), and always turns Langfuse off.

To publish it, `python -m demo.build_space` (in the main environment) writes two folders
without uploading anything. The index copy leaves out *The Romance of Lust*, a sexually
explicit novel, so the public demo covers 99 books; a local run uses your full index. Upload `.cache/space/index` as a Hugging Face dataset and
`.cache/space/app` as the Space. Then set `INDEX_REPO` as a Space variable and
`GROQ_API_KEY` as a Space secret. `.env` is never copied, and the build stops if a file in
the app folder looks like it contains a key.

## Vector storage

An empty `QDRANT_URL` uses embedded Qdrant in `.cache/qdrant`, which needs no server.
Only one process can open it at a time. Because this corpus is over 20,000 points,
Qdrant prints a `Local mode is not recommended` warning, which concerns performance and
does not affect answers.

To keep running Python locally against a Qdrant server, add
`QDRANT_URL=http://127.0.0.1:6333` to `.env`, then run:

```bash
docker compose up -d qdrant
python -m scripts.ingest --path data/gutenqa_chunks.parquet
```

The ingest reuses cached embeddings, so unchanged chunks aren't embedded again.

## Configuration

All settings are documented in [.env.example](./.env.example). The main ones are:

- `LLM_PROVIDER`: `groq` (default), `openai` or `ollama`.
- `LLM_FALLBACK_CHAIN`, `LLM_DAILY_TOKEN_BUDGET`: backup models and the daily budget.
- `PROFILE`: `laptop` (default, for 8 GB CPU-only machines) or `server`.
- `RETRIEVAL_RANKING`: `bm25` (the `laptop` default) or `rrf` (the `server` default).
- `QDRANT_URL`: use a Qdrant server. Empty means embedded local storage.
- `REQUIRE_AUTH`, `API_KEY`: require a `Bearer` token. This is for development only.

## Monitoring

`GET /metrics` exposes Prometheus metrics. Set `LANGFUSE_ENABLED=true` to trace each
query. The `query` entry then sends the question and answer to Langfuse, while LLM
entries hold only text lengths. Set `LANGFUSE_CAPTURE_QUERY_TEXT=false` for shared
demos. See [docs/running.md](./docs/running.md).

## Development

```bash
pip install -e '.[dev]'
ruff check src tests && mypy src && pytest -q
python -m src.evaluation.retrieval_gate         # BM25 regression gate, no LLM calls
python -m src.evaluation.run_eval --limit 10 --max-workers 1    # RAGAS smoke test
python -m scripts.benchmark --questions 20       # latency and cost, real LLM calls
python -m scripts.calibrate_evidence --sample 300               # retrieval, no LLM calls
```

CI runs the retrieval gate on every push and pull request. It indexes the full corpus,
scores BM25 on the 300 questions from the table above, and fails if a metric falls below
its floor in [retrieval_floors.json](./src/evaluation/retrieval_floors.json), set about one
percentage point under the measured scores. It does not cover dense retrieval, the
reranker or answer quality, which still need the manual commands above.
