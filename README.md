# Agent-tracer

[![CI](https://github.com/Marianandrade23/agent-tracer/actions/workflows/ci.yml/badge.svg)](https://github.com/Marianandrade23/agent-tracer/actions)

Agent-tracer is a small tracing library for LLM agents that I'm building as a learning project. Right now it records each step of an agent run (agent calls, LLM calls and tool calls), counts tokens and cost, and shows which agent spent what.

The long-term goal is to also score answers and catch quality or cost regressions in CI, but that part isn't built yet. See the [roadmap](#roadmap) for where things stand.

## Why I'm building this

While working on a multi-agent project, I kept running into the same problem: when the final answer was wrong, I had no easy way to see which agent or which tool call caused it. I wanted to understand how observability tools work, so I decided to build a simple one myself.

## Try it (no API key needed)

```bash
pip install -e .
python examples/quickstart.py
```

The example fakes a small research assistant: four agents and a search tool that times out once (on purpose, so you can see how errors show up). No real LLM is called. The output looks like this:

```
Spans
SPAN                                             TIME
run research-question                           523ms
  invoke_agent planner                           60ms
    chat gpt-4o-mini [510/282 tok] $0.0002       60ms
  invoke_agent researcher                       343ms
    execute_tool web_search ERROR TimeoutError  117ms
    execute_tool web_search                      59ms
    execute_tool web_search                     104ms
    chat gpt-4o [443/339 tok] $0.0045            64ms
  invoke_agent writer                           119ms
    chat gpt-4o [484/302 tok] $0.0042            50ms
    invoke_agent fact_checker                    69ms
      chat gpt-4o-mini [638/126 tok] $0.0002     69ms

Cost by agent
AGENT         RUNS  LLM  TOOLS  TOKENS IN/OUT     COST  ERRORS
researcher       1    1      3        443/339  $0.0045       1
writer           1    1      0        484/302  $0.0042       0
planner          1    1      0        510/282  $0.0002       0
fact_checker     1    1      0        638/126  $0.0002       0
```

After a run you can look at it again with `agent-tracer runs` and `agent-tracer show <run id>`.

## Using it in your own agent

```python
import agent_tracer

agent_tracer.init("agent_tracer.db", service_name="support-bot")

with agent_tracer.run("answer-ticket"):
    with agent_tracer.agent("researcher"):
        with agent_tracer.llm("gpt-4o-mini", provider="openai") as call:
            reply = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
            call.usage(reply.usage.prompt_tokens, reply.usage.completion_tokens)


@agent_tracer.tool("crm_lookup")  # the helpers also work as decorators
def crm_lookup(customer_id): ...
```

By default it doesn't save prompts or responses, since those can contain personal data. Pass `capture_content=True` if you want them.

## Some choices I made (and why)

- **I used OpenTelemetry instead of my own format.** Spans follow the [OTel GenAI conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) (`gen_ai.usage.input_tokens`, `invoke_agent`, `execute_tool`, ...). I learned that this means tools like Jaeger or Grafana Tempo can read them without any extra work.
- **Unknown models show as "unpriced", not $0.** I didn't want a missing price to look like a free call. Model names are matched by longest prefix, so `gpt-4o-mini-2024-07-18` gets the mini price and not the `gpt-4o` one.
- **Each call is charged to the closest agent.** With nested agents, a parent agent shouldn't look expensive just because its children made calls.
- **Tokens are only counted on LLM spans.** Some frameworks also put token totals on agent spans, which would count everything twice.
- **Tracing shouldn't break the agent.** If `init()` was never called, the helpers fall back to the global OTel provider or just do nothing. Errors get recorded and then re-raised unchanged.

## What I learned so far

- How OpenTelemetry spans, context and providers work
- Why cost tracking is harder than it looks (nesting, double counting, model names)
- Setting up CI with GitHub Actions on several Python versions

## Known limitations

- Prices are hard-coded, so they can go out of date.
- The only storage is SQLite.
- I've only tested it with the example and the unit tests, not with a real production agent yet.

## Roadmap

- [x] **Phase 1: Tracing core.** OTel spans for agents, LLM calls and tools, token and cost tracking, SQLite storage, per-agent breakdown, CLI.
- [ ] **Phase 2: Dashboard.** A FastAPI service and a Streamlit dashboard to browse runs.
- [ ] **Phase 3: Evaluation.** LLM-as-judge scores for RAG answers (faithfulness, relevance, context recall).
- [ ] **Phase 4: Checking the judge.** Compare the judge with answers I label by hand and measure how often they agree (Cohen's kappa).
- [ ] **Phase 5: CI check.** A GitHub Action that runs evals on each pull request and fails if quality, cost or latency gets worse.
- [ ] **Phase 6: Real demo.** Instrument one of my other projects and send traces to Jaeger/Grafana with Docker Compose.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

CI runs lint, the format check and the tests on Python 3.11, 3.12 and 3.13.

Feedback and issues are very welcome, I'm still learning!

## License

MIT
