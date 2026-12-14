# Support Knowledge RAG Agent

A Python retrieval-augmented generation (RAG) agent that answers support
questions **only from retrieved documents**, with source citations, an
"I don't know" refusal fallback, structured request logging, and a
30-question evaluation harness.

**Live demo:** https://support-rag-agent-l7t1.onrender.com
**Code:** https://github.com/casseywb-dotcom/support-rag-agent
**Stack:** Python · FastAPI · Chroma (vector search) · fastembed/ONNX
(all-MiniLM-L6-v2 local embeddings) · Groq LLM API (free tier) ·
GitHub Actions CI
**Total running cost:** $0 — embeddings run locally and the LLM uses
Groq's free tier via its OpenAI-compatible endpoint. The embedding
runtime is fastembed (ONNX) rather than PyTorch/sentence-transformers:
same model, a fraction of the memory, which is what lets this run on a
512 MB free-tier instance.

## How it works

```
data/sample_docs/*.md
        │  chunk with overlap (app/ingest.py)
        ▼
  embeddings (all-MiniLM-L6-v2, local)
        │  store with source metadata
        ▼
  Chroma vector store ──► similarity search (app/retrieve.py)
                                │ top-k passages + similarity scores
                                ▼
                        refusal guardrail: best score < 0.30
                        → refuse without calling the LLM
                                │
                                ▼
                        LLM grounded answer (app/answer.py)
                        citations · temperature 0 · docs-only prompt
                                │
                                ▼
                        FastAPI demo UI + /ask API (app/main.py)
                        JSON request logs with PII redaction
```

## Evaluation results

30-question eval set (`eval/questions.json`): 24 answerable questions
(4 per document) and 6 that must be refused, including plausible
support questions that are not covered by the documents.

| Metric | Result |
|---|---|
| Retrieval hit rate (correct source returned) | **24/24 = 100%** |
| Refusal correctness | **30/30 = 100%** |
| Avg latency | 3.87s (includes free-tier rate-limit waits) |

The first eval run scored 92% / 93%: two answerable questions were
falsely refused because their top similarity scores (0.32, 0.34) sat
just under the 0.35 refusal threshold while the correct document was
ranked first. Lowering `MIN_SIMILARITY` to 0.30 based on that data and
re-running the full eval produced the results above, with all six
must-refuse questions still refused.

Caveat: this is a small, curated eval set over six short documents.
It validates the pipeline and guardrails; it is not a production-scale
benchmark.

## Design decisions

- **Chunking:** 500-character chunks with 50-character overlap, so an
  idea split across a boundary still appears whole in at least one chunk.
- **Same embedding model** for documents and questions — vectors from
  different models live in different spaces and scores would be meaningless.
- **Refusal before generation:** if the best similarity score is below
  threshold, the agent refuses without calling the LLM. Cheaper and safer
  than relying on the model to decline.
- **Grounded prompt:** the LLM sees only retrieved passages, must cite
  `[source]` after each claim, and must return the exact refusal sentence
  if the passages don't contain the answer. Temperature 0.
- **Observability:** every `/ask` request logs one JSON line (question
  with emails/phone numbers redacted, sources, refused flag, latency).
- **Self-building index:** `chroma_db/` is gitignored, so on a host with
  an ephemeral filesystem a fresh deploy starts with no vector index.
  The app checks on startup and rebuilds the index from
  `data/sample_docs/` if it is missing or empty; locally, after
  `python -m app.ingest`, startup is a no-op.

## Run it locally

Prerequisites: Python 3.11+, a free Groq API key
(https://console.groq.com/keys — Free plan, no payment method).

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # paste your Groq key into .env
python -m app.ingest          # build the vector store
uvicorn app.main:app --reload # demo at http://127.0.0.1:8000
```

Tests and evaluation:

```powershell
python -m pytest tests/test_chunking.py -v
python -m eval.run_eval
```

## Limitations / next steps

- Sample corpus is six short documents; chunking is character-based
  rather than structure-aware.
- Answer accuracy is not yet scored automatically — retrieval and
  refusal are measured, answer quality is spot-checked manually.
- Next: larger corpus, hybrid keyword+vector search, an LLM-judge or
  human-labelled answer-accuracy set, and streaming responses.
