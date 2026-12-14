"""Evaluation run: 30 questions through answer_question().

Reports:
- retrieval hit rate: expected source appears in returned sources
  (answerable questions only)
- refusal correctness: should_refuse matches refused (all questions)
- average latency

Run from the project root:  python -m eval.run_eval
"""
import json
import time
from pathlib import Path

from app.answer import answer_question

QUESTIONS = Path(__file__).parent / "questions.json"


def main():
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    hits = answerable = refusal_correct = 0
    latencies = []

    for q in questions:
        start = time.time()
        result = answer_question(q["question"])
        latency = time.time() - start
        latencies.append(latency)

        refusal_ok = result["refused"] == q["should_refuse"]
        refusal_correct += refusal_ok

        if not q["should_refuse"]:
            answerable += 1
            hit = q["expected_source"] in result["sources"]
            hits += hit
            status = "HIT " if hit else "MISS"
        else:
            status = "REFUSED" if result["refused"] else "ANSWERED (bad)"

        print(f"[{status}] {q['question']}  ({latency:.2f}s)")

    print()
    print(f"Eval questions:        {len(questions)}")
    print(f"Retrieval hit rate:    {hits}/{answerable} = {hits / answerable:.0%}")
    print(f"Refusal correctness:   {refusal_correct}/{len(questions)} = {refusal_correct / len(questions):.0%}")
    print(f"Avg latency:           {sum(latencies) / len(latencies):.2f}s")


if __name__ == "__main__":
    main()
