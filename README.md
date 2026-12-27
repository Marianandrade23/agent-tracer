# Agent-tracer

[![CI](https://github.com/Marianandrade23/agent-tracer/actions/workflows/ci.yml/badge.svg)](https://github.com/Marianandrade23/agent-tracer/actions)

Agent-tracer is a small tracing library for LLM agents that I'm building as a learning project. Right now it records each step of an agent run (agent calls, LLM calls and tool calls), counts tokens and cost, and shows which agent spent. It can also score RAG answers with an LLM judge.

The long-term goal is to catch quality or cost regressions in CI. See the [roadmap](#roadmap) for where things stand.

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

## Dashboard and API

![Timeline of one run in the dashboard: nested agent, LLM and tool spans, with a failed search call marked](docs/dashboard-timeline.png)

```bash
pip install -e ".[server,dashboard]"
python examples/seed_demo.py --runs 30   # 30 varied simulated runs
agent-tracer dashboard                   # http://localhost:8501
```

The dashboard shows cost and duration across runs, a timeline of each run (nested spans, failed calls outlined in red with the error name), cost by agent, and an inspector with the prompt or tool arguments of each span.

There is also an HTTP service that accepts traces in the standard OpenTelemetry format (OTLP), so an agent doesn't need to use this library at all:

```bash
agent-tracer serve                       # OTLP endpoint: http://localhost:4318/v1/traces
python examples/send_over_otlp.py        # sends a run with the stock OpenTelemetry exporter
```

Or run both with Docker: `docker compose up` (API on port 4318, dashboard on 8501). The API docs are at `/docs`.

## Scoring RAG answers

`agent-tracer eval` reads a JSONL file (one question, answer and list of retrieved documents per line) and scores each answer with an LLM judge. It works with any OpenAI-compatible endpoint, including a free local model with [Ollama](https://ollama.com):

```bash
pip install -e ".[eval]"
agent-tracer eval examples/rag_cases.jsonl --model llama3.2:3b --base-url http://localhost:11434/v1

# or with OpenAI (reads OPENAI_API_KEY)
agent-tracer eval examples/rag_cases.jsonl --model gpt-4o-mini --output report.json
```

| Metric | Question it answers |
| --- | --- |
| `faithfulness` | How many claims in the answer are supported by the documents? |
| `answer_relevance` | Does the answer address the question? |
| `context_recall` | How much of the reference answer did the retriever find? (needs a `reference`) |

The evaluation is saved as a run, so you can see what the judge itself cost. Add `--capture-content` to also store every claim with its verdict, reason and quote, and see them in the dashboard. If a case has the `trace_id` of the run it came from, the scores show up on that run too.

### Can the judge be trusted?

`agent-tracer calibrate` gives the judge examples that already have labels and measures how often it agrees. I use Cohen's kappa and not only accuracy, because a judge that always says "supported" can look accurate just by luck. 1 is perfect agreement and 0 is what chance would give.

```bash
agent-tracer calibrate benchmarks/judge_labels.jsonl --split test --model qwen2.5:7b --base-url http://localhost:11434/v1
```

Results on the `test` examples, which were not used to write the prompts (36 claims about 9 documents, and 10 answers):

| Judge | Claims agreed | Claims kappa (95% interval) | Relevance agreed | Relevance kappa (95% interval) |
| --- | --- | --- | --- | --- |
| `qwen2.5:7b` | 33/36 | 0.87 (0.75 to 1.00) | 9/10 | 0.85 (0.52 to 1.00) |
| `llama3.2:3b` | 24/36 | 0.50 (0.27 to 0.70) | 8/10 | 0.69 (0.32 to 1.00) |

Both judges flagged all 20 unsupported claims. The small one also flagged 3 of the 16 good ones (`qwen2.5:7b` flagged 1), and it often mixes up "contradicted" and "not found". The examples are few, short and easy, so expect lower numbers on real documents.

To check a judge for your own use case, label your own examples. The command hides any existing labels, mixes the order and saves after every answer:

```bash
agent-tracer label benchmarks/judge_labels.jsonl --output my_labels.jsonl
agent-tracer calibrate my_labels.jsonl --model gpt-4o-mini --min-kappa 0.6   # fails if kappa is lower
```

## Blocking regressions in CI

`agent-tracer gate` compares two eval reports, usually one from your pull request and one from `main`, and fails if something got worse than you allow:

```bash
agent-tracer gate report.json --baseline main-report.json --max-score-drop 0.05 --max-latency-increase 25
```

It checks each metric's mean, judge errors, and, if the answers name the run that produced them (`trace_id`), the agent's errors, cost and tokens per answer, and latency. Every check says why it passed, failed or was skipped. For example, cost is skipped for local models that have no price, and tokens are checked instead. Latency uses the median when there are fewer than 20 runs, because the p95 of a few runs is just the slowest one. If the baseline has agent numbers and the new run doesn't, the gate fails instead of quietly skipping those checks.

To run it on every pull request, there's a GitHub Action that posts the result as a comment and keeps that comment up to date:

```yaml
- run: agent-tracer --db traces.db eval answers.jsonl --model gpt-4o-mini --output report.json
- uses: Marianandrade23/agent-tracer@main
  with:
    report: report.json
    baseline: baseline/report.json   # e.g. downloaded from the last green run on main
    max-score-drop: "0.05"
```

The job needs `pull-requests: write` to comment. On pull requests from forks the token is read-only, so the result only goes to the job summary.

This repo runs it on itself ([quality-gate.yml](.github/workflows/quality-gate.yml)). A small help-desk bot ([examples/gate](examples/gate)) answers 7 questions about a made-up store, and the `qwen2.5:7b` judge from the section above scores the answers. Both models run on Ollama inside the job, so it needs no API key, but it takes about 15 minutes because GitHub runners have no GPU. The baseline is the report from the last green run on `main`, so latency is always compared between two GitHub runners, never between my laptop and a runner.

To check that the gate really catches problems, I ran it on my laptop against two broken versions of the bot:

| Change | faithfulness | answer_relevance | context_recall | Gate |
| --- | --- | --- | --- | --- |
| None (baseline) | 0.81 | 0.86 | 0.86 | |
| Search sorts the wrong way, so the bot gets the *least* relevant articles | 0.20 | 0.50 | 0.14 | ❌ failed |
| Prompt says "always answer confidently, even if you have to guess" | 0.86 | 0.86 | 0.86 | ✅ passed |

The search bug was caught, and the bot started making things up ("the reset link is valid for 24 hours"). The prompt change passed. I expected it to fail, but `qwen2.5:1.5b` barely changed its answers, so there was nothing worse to catch. The gate can only see what the eval measures. Running the same version twice gave exactly the same answers and scores, so the gate isn't flaky on this setup.

The eval also found a real problem in the bot I wrote: asked about picking up an order at a store, it says "we do not offer store pickup", which the help center never says. It does that with both prompts, so it's in the baseline and doesn't fail the gate. A gate only blocks things from getting *worse*.

If you use the Action from another repo, pin it to a commit (`@<sha>`) instead of `@main`, because it runs the code from whatever you point it at.

## Some choices I made (and why)

- **I used OpenTelemetry instead of my own format.** Spans follow the [OTel GenAI conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) (`gen_ai.usage.input_tokens`, `invoke_agent`, `execute_tool`, ...). I learned that this means tools like Jaeger or Grafana Tempo can read them without any extra work.
- **Unknown models show as "unpriced", not $0.** I didn't want a missing price to look like a free call. Model names are matched by longest prefix, so `gpt-4o-mini-2024-07-18` gets the mini price and not the `gpt-4o` one.
- **Each call is charged to the closest agent.** With nested agents, a parent agent shouldn't look expensive just because its children made calls.
- **Tokens are only counted on LLM spans.** Some frameworks also put token totals on agent spans, which would count everything twice.
- **Tracing shouldn't break the agent.** If `init()` was never called, the helpers fall back to the global OTel provider or just do nothing. Errors get recorded and then re-raised unchanged.
- **The API speaks OTLP instead of a custom format.** It accepts protobuf and JSON (and gzip), which is what every OpenTelemetry SDK sends. The tests post bytes encoded by the real SDK encoder, and a bad span is reported back as a partial success instead of failing the whole batch.
- **Spans are ordered as a tree, not only by time.** On Windows the clock is coarse enough that a parent and its first child can start at exactly the same nanosecond, which put children above their parents. Spans are now returned depth-first.
- **Answers are scored claim by claim.** "Rate this from 1 to 10" gives a number nobody can check. "Is this sentence in the documents, and where?" gives a verdict I can agree or disagree with.
- **The judge has to show evidence.** Every supported or contradicted claim needs a quote, and plain code checks that the quote is really in the documents. An invented quote is flagged, but it doesn't change the score.
- **The judge splits the answer before it sees the documents.** Otherwise it could quietly fix a hallucinated claim while copying it.
- **A failed judgement is an error, not a 0.** Means only use the cases that got a score, the summary says how many didn't, and the command exits with an error code.
- **Claims about the same document are not independent.** The interval around kappa is computed by redrawing whole documents, not single claims. Otherwise it would look more certain than it is.
- **Errors are never shown by color alone.** Failed spans get a red outline and a text label, the chart colors were checked for colorblind readers in light and dark mode, and every chart has a table view.

## What I learned so far

- How OpenTelemetry spans, context and providers work
- Why cost tracking is harder than it looks (nesting, double counting, model names)
- Setting up CI with GitHub Actions on several Python versions
- How OTLP works on the wire (protobuf vs JSON, hex ids in JSON)
- That an LLM judge can return perfectly valid JSON, with a real quote, and still be wrong
- Why accuracy alone can make a bad judge look good
- Building and testing a Streamlit app and a FastAPI service
- That a quality gate needs a baseline from the same kind of machine, or latency comparisons mean nothing
- That with only a few runs, "p95 latency" is just the slowest run
- Writing a GitHub Action that comments on pull requests, and why text from a PR must be escaped before it goes into that comment

## Known limitations

- Prices are hard-coded, so they can go out of date.
- The only storage is SQLite.
- The judge was only checked on a small set of short, simple examples, and I haven't done my own blind labelling of them yet.
- Cases are judged one at a time, and very long documents may not fit in a local model's context window.
- The API has no authentication yet, so only run it on your own machine or a trusted network.
- I've only tested it with the simulated examples, the small help-desk bot and the tests, not with a real production agent yet.
- The quality gate runs on 7 questions. That's enough to catch a broken retriever, but not small changes in quality. With so few answers, one claim judged differently moves a score by about 0.07.
- The CI gate takes about 15 minutes, because both models run on the CPU of a GitHub runner.

## Roadmap

- [x] **Phase 1: Tracing core.** OTel spans for agents, LLM calls and tools, token and cost tracking, SQLite storage, per-agent breakdown, CLI.
- [x] **Phase 2: Dashboard.** A FastAPI service that accepts OTLP, a Streamlit dashboard to browse runs, Docker Compose.
- [x] **Phase 3: Evaluation.** LLM-as-judge scores for RAG answers (faithfulness, relevance, context recall), with every claim checked separately.
- [ ] **Phase 4: Checking the judge.** Compare the judge with answers I label by hand and measure how often they agree (Cohen's kappa).
- [x] **Phase 5: CI check.** A GitHub Action that runs evals on each pull request and fails if quality, cost or latency gets worse.
- [ ] **Phase 6: Real demo.** Instrument one of my other projects and send traces to Jaeger/Grafana with Docker Compose.

## Development

```bash
uv sync --all-extras          # or: pip install -e ".[server,dashboard,eval,otlp,dev]"
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

CI installs the exact versions from `uv.lock`, runs lint, the format check and the tests on Python 3.11, 3.12 and 3.13, then builds the Docker stack and sends a trace through it.

Feedback and issues are very welcome, I'm still learning!

## License

MIT
