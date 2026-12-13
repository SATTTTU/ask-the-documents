"""Run every question in questions.json against a running service and score it.

This is the optional "stretch" evaluation script. It checks three things per
question:

* did the service agree with us about whether the question is answerable?
* for answerable questions, did it cite the expected document?
* does the answer contain the key facts (prices, numbers, times) we expect?

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --base-url http://127.0.0.1:8000 --strict
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "questions.json"

# The facts a correct answer must contain. Numbers and times are the parts that
# are easy to hallucinate, so they make a good cheap check.
KEY_FACTS = {
    "q1": ["25", "349"],
    # The question asks about members only, so 30 is the required fact; the
    # non-member 14-day window is optional context.
    "q2": ["30"],
    "q3": ["9:30", "19:00"],
    "q4": ["60", "2"],
    "q5": ["90"],
    "q6": [],
}


def check_facts(question_id: str, answer: str) -> bool:
    facts = KEY_FACTS.get(question_id, [])
    return all(fact in answer for fact in facts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument(
        "--timeout", type=float, default=120.0, help="Per-request timeout (s)"
    )
    parser.add_argument(
        "--strict", action="store_true", help="Exit 1 unless every question passes"
    )
    parser.add_argument("--json-out", type=Path, help="Write raw results as JSON")
    args = parser.parse_args()

    cases = json.loads(args.questions.read_text(encoding="utf-8"))
    rows = []
    raw = []
    with httpx.Client(timeout=args.timeout) as client:
        for case in cases:
            response = client.post(
                f"{args.base_url.rstrip('/')}/ask",
                json={"question": case["question"]},
            )
            response.raise_for_status()
            body = response.json()

            answerable_ok = body["answerable"] == case["answerable"]
            if case["source_document"]:
                cited = {source["document"] for source in body["sources"]}
                source_ok = case["source_document"] in cited
            elif not case["answerable"]:
                source_ok = not body["sources"]
            else:
                source_ok = True
            facts_ok = check_facts(case["id"], body["answer"])
            if not case["answerable"]:
                facts_ok = body["answerable"] is False
            passed = answerable_ok and source_ok and facts_ok

            rows.append(
                {
                    "id": case["id"],
                    "language": case["language"],
                    "answerable_match": answerable_ok,
                    "source_match": source_ok,
                    "facts_match": facts_ok,
                    "passed": passed,
                    "answer": body["answer"],
                    "documents": sorted(
                        {source["document"] for source in body["sources"]}
                    ),
                }
            )
            raw.append({"question": case, "response": body})

    header = f"{'id':<4} {'lang':<5} {'answerable':<11} {'source':<7} {'facts':<6} result"
    print(header)
    print("-" * len(header))
    for row in rows:
        mark = lambda ok: "ok" if ok else "FAIL"
        print(
            f"{row['id']:<4} {row['language']:<5} {mark(row['answerable_match']):<11} "
            f"{mark(row['source_match']):<7} {mark(row['facts_match']):<6} "
            f"{'PASS' if row['passed'] else 'FAIL'}"
        )

    passed = sum(row["passed"] for row in rows)
    total = len(rows)
    print()
    print("Answers:")
    for row in rows:
        docs = ", ".join(row["documents"]) or "no sources"
        print(f"  {row['id']}: {row['answer']!r}  [{docs}]")
    print()
    print(f"Score: {passed}/{total} ({passed / total:.0%})")

    if args.json_out:
        args.json_out.write_text(
            json.dumps({"rows": rows, "raw": raw}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if args.strict and passed != total:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
