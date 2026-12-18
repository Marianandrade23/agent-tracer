"""How often does the judge agree with hand-written labels?

    python benchmarks/judge_accuracy.py --model qwen2.5:7b --base-url http://localhost:11434/v1

Prompts were chosen using only the "dev" examples. The "test" examples are for the
final number: don't tune on them, or the number stops meaning anything.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from agent_tracer.evals import Judge, JudgeError, JudgeUnavailable
from agent_tracer.evals.metrics import Case, answer_relevance, verify_claims

HERE = Path(__file__).parent


def load(name: str, split: str) -> list[dict]:
    lines = (HERE / name).read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, lines) if row["split"] == split]


def report(title: str, pairs: list[tuple[str, str, str]], seconds: float, show: bool) -> None:
    right = sum(expected == got for _, expected, got in pairs)
    print(f"{title}: {right}/{len(pairs)} = {right / len(pairs):.0%} ({seconds:.0f}s)")
    for (expected, got), count in sorted(Counter((e, g) for _, e, g in pairs if e != g).items()):
        print(f"    {count} x {expected} judged {got}")
    if show:
        for text, expected, got in pairs:
            if expected != got:
                print(f"    - {text} [expected {expected}, got {got}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    judge = Judge(args.model, base_url=args.base_url, timeout=300)
    show = args.split == "dev"  # seeing test mistakes would tempt you to tune on them

    start, pairs = time.perf_counter(), []
    for row in load("judge_claims.jsonl", args.split):
        texts = [c["claim"] for c in row["claims"]]
        try:
            got = [claim.verdict for claim in verify_claims(judge, texts, row["documents"])]
        except JudgeUnavailable:
            raise
        except JudgeError:
            got = ["error"] * len(texts)
        pairs += [(c["claim"], c["label"], verdict) for c, verdict in zip(row["claims"], got, strict=True)]
    report(f"claims ({args.split})", pairs, time.perf_counter() - start, show)

    start, pairs = time.perf_counter(), []
    for row in load("judge_relevance.jsonl", args.split):
        case = Case(id="x", question=row["question"], answer=row["answer"], contexts=[])
        try:
            got = answer_relevance(judge, case).label
        except JudgeUnavailable:
            raise
        except JudgeError:
            got = "error"
        pairs.append((f"{row['question']} -> {row['answer']}", row["label"], got))
    report(f"relevance ({args.split})", pairs, time.perf_counter() - start, show)


if __name__ == "__main__":
    main()
