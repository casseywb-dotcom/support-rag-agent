"""FastAPI app: demo UI at /, JSON API at /ask, health at /health.

Every /ask request is logged as one JSON line (question with PII
redacted, sources, refused flag, latency) for observability.

On startup the vector index is built if it is missing or empty.
That matters on hosts with an ephemeral filesystem (e.g. Render's
free tier): chroma_db/ is gitignored, so a fresh deploy has no
index until something creates it. Locally, where ingest has already
run, startup is a no-op.
"""
import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

import chromadb
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.answer import answer_question


def ensure_index() -> None:
    """Build the Chroma index from data/sample_docs/ if it is absent."""
    try:
        client = chromadb.PersistentClient(
            path=os.getenv("CHROMA_PATH", "./chroma_db")
        )
        if client.get_collection("support_docs").count() > 0:
            return
    except Exception:
        pass  # No collection yet — build it below.
    from app.ingest import embed_and_store, load_documents

    stored = embed_and_store(load_documents())
    print(f"Startup ingest: stored {stored} chunks")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_index()
    yield


app = FastAPI(title="Support Knowledge RAG Agent", lifespan=lifespan)
LOG_PATH = Path(__file__).parent.parent / "logs.jsonl"

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE_RE = re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b")


def redact_pii(text: str) -> str:
    """Strip emails and phone numbers before logging (PII guardrail)."""
    return PHONE_RE.sub("[phone]", EMAIL_RE.sub("[email]", text))


class AskRequest(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!doctype html>
    <html><head><title>Support Knowledge RAG Agent</title>
    <style>
      body { font-family: system-ui, sans-serif; max-width: 720px;
             margin: 40px auto; padding: 0 16px; color: #1f2937; }
      h1 { font-size: 22px; }
      .sub { color: #6b7280; margin-bottom: 20px; }
      input { width: 78%; padding: 10px; font-size: 16px; }
      button { padding: 10px 18px; font-size: 16px; cursor: pointer; }
      #out { margin-top: 24px; white-space: pre-wrap; line-height: 1.5; }
      .src { color: #6b7280; font-size: 14px; margin-top: 10px; }
    </style></head>
    <body>
      <h1>Support Knowledge RAG Agent</h1>
      <div class="sub">Answers only from the support documents, with citations.
      Ask something off-topic and it will refuse instead of hallucinating.</div>
      <input id="q" placeholder="How do I reset my password?"
             onkeydown="if(event.key==='Enter')ask()">
      <button onclick="ask()">Ask</button>
      <div id="out"></div>
      <script>
        async function ask() {
          const q = document.getElementById('q').value;
          const out = document.getElementById('out');
          out.textContent = 'Thinking...';
          const r = await fetch('/ask', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({question: q})
          });
          const d = await r.json();
          out.innerHTML = d.answer.replace(/</g, '&lt;') +
            (d.sources.length
              ? '<div class="src">Sources: ' + d.sources.join(', ') +
                ' &middot; ' + d.latency_seconds + 's</div>'
              : '<div class="src">' + d.latency_seconds + 's</div>');
        }
      </script>
    </body></html>
    """


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest):
    start = time.time()
    result = answer_question(req.question)
    latency = round(time.time() - start, 3)
    log_line = {
        "question": redact_pii(req.question),
        "sources": result["sources"],
        "refused": result["refused"],
        "latency_seconds": latency,
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_line) + "\n")
    return {**result, "latency_seconds": latency}
