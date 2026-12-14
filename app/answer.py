"""Grounded answering with guardrails.

Answers ONLY from retrieved passages, cites sources, and refuses when
retrieval is weak or the question is off-topic. The refusal happens
BEFORE calling the LLM when similarity is too low: cheaper and safer
than asking the model to behave.
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

from app.retrieve import retrieve

load_dotenv()

REFUSAL = "I don't know — that's not covered in the support documents I have."

SYSTEM_PROMPT = """You are a support assistant. Answer the user's question
using ONLY the passages provided below. Rules:
- If the passages do not contain the answer, reply with exactly:
  "I don't know — that's not covered in the support documents I have."
- Cite the source filename in [brackets] after each claim, like [password-reset.md].
- Never use knowledge from outside the passages.
- Be concise and specific."""


def answer_question(question: str) -> dict:
    """Return {'answer': str, 'sources': [filenames], 'refused': bool}."""
    top_k = int(os.getenv("TOP_K", "4"))
    min_similarity = float(os.getenv("MIN_SIMILARITY", "0.35"))

    passages = retrieve(question, top_k=top_k)

    # Guardrail 1: weak retrieval -> refuse without calling the LLM.
    if not passages or passages[0]["score"] < min_similarity:
        return {"answer": REFUSAL, "sources": [], "refused": True}

    context = "\n\n".join(
        f"[{p['source']}] (similarity {p['score']})\n{p['text']}" for p in passages
    )

    client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
    )
    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Passages:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    answer = response.choices[0].message.content.strip()

    # Guardrail 2: the model itself decided the passages don't answer it.
    refused = REFUSAL.split("—")[0].strip().lower() in answer.lower()
    sources = [] if refused else list(dict.fromkeys(p["source"] for p in passages if p["score"] >= min_similarity))
    return {"answer": answer, "sources": sources, "refused": refused}
