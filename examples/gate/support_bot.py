"""A small help-desk bot for the quality gate to watch.

It finds the two help-center articles that best match a question, then asks a model
to answer from them. Every answer is traced, and its run id goes into the output, so
`agent-tracer eval` can score the answer and `agent-tracer gate` can compare what it cost.

    python examples/gate/support_bot.py --model qwen2.5:1.5b \
        --base-url http://localhost:11434/v1 --db gate.db --output answers.jsonl
    agent-tracer --db gate.db eval answers.jsonl --model qwen2.5:7b \
        --base-url http://localhost:11434/v1 --output report.json
    agent-tracer gate report.json --baseline main-report.json

Try making SYSTEM_PROMPT worse (e.g. tell it to guess when unsure) and the gate
should go red.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import httpx

import agent_tracer

HERE = Path(__file__).parent
OPENAI_URL = "https://api.openai.com/v1"
SYSTEM_PROMPT = (
    "You answer customer questions for an online store. Use only the help-center articles "
    "in the user message. If they don't contain the answer, say you don't know and suggest "
    "contacting support. Answer in one or two sentences."
)
# Too common to say which article a question is about.
STOPWORDS = frozenset(
    {"a", "an", "and", "are", "be", "by", "can", "do", "does", "for", "how", "i", "if", "in", "is"}
    | {"it", "long", "many", "my", "of", "on", "or", "the", "to", "what", "when", "will", "with"}
    | {"you", "your"}
)


def load_articles(path: Path) -> list[str]:
    """One article per '# Heading' section."""
    sections = re.split(r"^# ", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return [section.strip() for section in sections if section.strip()]


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS


def search(articles: list[str], question: str, k: int = 2) -> list[str]:
    with agent_tracer.tool("search_help_center") as span:
        span.input({"question": question})
        wanted = words(question)
        ranked = sorted(articles, key=lambda article: len(wanted & words(article)), reverse=True)
        found = ranked[:k]
        span.output([article.split("\n", 1)[0] for article in found])
        return found


def ask(client: httpx.Client, args: argparse.Namespace, question: str, articles: list[str]) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Articles:\n\n" + "\n\n".join(articles) + f"\n\nQuestion: {question}"},
    ]
    with agent_tracer.llm(args.model) as call:
        call.input(messages)
        response = client.post(
            f"{args.base_url.rstrip('/')}/chat/completions",
            json={"model": args.model, "messages": messages, "temperature": 0},
        )
        response.raise_for_status()
        payload = response.json()
        text = (payload["choices"][0]["message"].get("content") or "").strip()
        usage = payload.get("usage") or {}
        call.usage(usage.get("prompt_tokens"), usage.get("completion_tokens")).output(text)
        if payload.get("model"):
            call.response_model(payload["model"])
    return text


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    parser = argparse.ArgumentParser(description="Answer the test questions and trace every answer.")
    parser.add_argument("--model", required=True, help="e.g. qwen2.5:1.5b or gpt-4o-mini")
    parser.add_argument("--base-url", default=OPENAI_URL, help="any OpenAI-compatible endpoint")
    parser.add_argument("--db", default="agent_tracer.db", help="where traces go")
    parser.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    parser.add_argument("--articles", default=str(HERE / "help_center.md"))
    parser.add_argument("--output", required=True, help="JSONL of answers, ready for agent-tracer eval")
    args = parser.parse_args(argv)

    if client is None:
        key = os.environ.get("SUPPORT_BOT_API_KEY")
        if not key and args.base_url.rstrip("/") == OPENAI_URL:
            key = os.environ.get("OPENAI_API_KEY")
        client = httpx.Client(timeout=300, headers={"authorization": f"Bearer {key}"} if key else {})
    articles = load_articles(Path(args.articles))
    lines = Path(args.questions).read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]

    # Not traced: the first request also loads the model, and would make the latency check noise.
    try:
        ask(client, args, "Warm-up. Reply OK.", [])
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        print(f"Can't reach {args.model} at {args.base_url}: {exc}", file=sys.stderr)
        return 2

    agent_tracer.init(args.db, service_name="support-bot")
    cases, failed = [], 0
    try:
        for item in questions:
            question_id = item["id"]
            contexts: list[str] = []
            run = None
            try:
                with agent_tracer.run(f"answer {question_id}") as run, agent_tracer.agent("support-bot"):
                    contexts = search(articles, item["question"])
                    answer = ask(client, args, item["question"], contexts)
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                # The run is recorded with the error, and the gate counts agent errors.
                failed += 1
                print(f"{question_id}: failed: {exc}", file=sys.stderr)
                answer = "Sorry, something went wrong. Please contact support."
            print(f"{question_id}: {answer}")
            trace_id = run.trace_id if run else None
            cases.append({**item, "answer": answer, "contexts": contexts, "trace_id": trace_id})
    finally:
        agent_tracer.shutdown()

    Path(args.output).write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    print(f"\n{len(cases) - failed} of {len(cases)} answered, written to {args.output}")
    return 2 if failed == len(cases) else 0


if __name__ == "__main__":
    sys.exit(main())
