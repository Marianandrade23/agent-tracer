"""A simulated multi-agent research assistant. No API key needed.

    python examples/quickstart.py
    agentlens runs
    agentlens show <run id>

The model and search calls are fake (deterministic random numbers), but the
tracing is exactly what you would add to a real agent.
"""

import random
import time

import agentlens
from agentlens.cli import main as cli

rng = random.Random(7)
search_attempts = 0


def fake_model(prompt: str, model: str) -> tuple[str, int, int]:
    time.sleep(rng.uniform(0.03, 0.12))
    input_tokens = len(prompt.split()) * 4 + rng.randint(300, 900)
    output_tokens = rng.randint(80, 450)
    return f"<{model} answer to '{prompt[:40]}...'>", input_tokens, output_tokens


def ask(model: str, prompt: str) -> str:
    with agentlens.llm(model, provider="openai") as call:
        call.input([{"role": "user", "content": prompt}])
        text, input_tokens, output_tokens = fake_model(prompt, model)
        call.usage(input_tokens, output_tokens).output(text)
    return text


def web_search(query: str) -> list[str]:
    global search_attempts
    with agentlens.tool("web_search") as span:
        span.input({"query": query})
        search_attempts += 1
        time.sleep(rng.uniform(0.05, 0.15))
        if search_attempts == 1:
            raise TimeoutError("search API did not answer in 10s")
        results = [f"https://example.org/{query.replace(' ', '-')}/{i}" for i in range(3)]
        span.output(results)
        return results


def research(question: str) -> str:
    with agentlens.run("research-question") as run:
        with agentlens.agent("planner"):
            plan = ask("gpt-4o-mini", f"Break this question into search queries: {question}")

        with agentlens.agent("researcher"):
            sources = []
            for query in ["opentelemetry genai conventions", "llm agent tracing"]:
                for _attempt in range(2):  # retry once on timeout
                    try:
                        sources += web_search(query)
                        break
                    except TimeoutError:
                        continue
            notes = ask("gpt-4o", f"Summarize these sources for the plan {plan}: {sources}")

        with agentlens.agent("writer"):
            draft = ask("gpt-4o", f"Write a short answer to '{question}' using: {notes}")
            with agentlens.agent("fact_checker"):
                ask("gpt-4o-mini", f"List any claim in this draft not supported by the notes: {draft}")

    return run.trace_id


if __name__ == "__main__":
    agentlens.init("agentlens.db", service_name="research-assistant", capture_content=True)
    trace_id = research("How should I trace a multi-agent LLM system?")
    agentlens.flush()
    cli(["runs", "-n", "5"])
    print()
    cli(["show", trace_id[:12]])
