"""Record many varied simulated runs, so the dashboard has something to show.

    python examples/seed_demo.py --runs 30
    agent-tracer dashboard

Each run uses a different random seed: token counts, timings and which search
calls time out all vary. No API key needed, and no real model is called.
"""

import argparse
import random

import quickstart

import agent_tracer

QUESTIONS = [
    "How should I trace a multi-agent LLM system?",
    "What is the difference between faithfulness and relevance in RAG evaluation?",
    "How do I estimate the cost of an LLM agent per request?",
    "When should an agent retry a failed tool call?",
]

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--runs", type=int, default=30)
parser.add_argument("--db", default="agent_tracer.db")
args = parser.parse_args()

agent_tracer.init(args.db, service_name="research-assistant", capture_content=True)
for i in range(args.runs):
    quickstart.rng = random.Random(i)
    # About a third of runs hit a search timeout on their first call.
    quickstart.search_attempts = 0 if i % 3 == 0 else 1
    quickstart.research(QUESTIONS[i % len(QUESTIONS)])
agent_tracer.shutdown()
print(f"Recorded {args.runs} runs in {args.db}. Open them with: agent-tracer dashboard --db {args.db}")
