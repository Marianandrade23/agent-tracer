"""Command line: inspect recorded runs without opening a dashboard.

agent-tracer runs              # recent runs with tokens, cost and errors
agent-tracer show 3f9a1c       # span tree, per-agent cost and scores for one run
agent-tracer eval cases.jsonl  # score RAG answers with an LLM judge
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import agent_tracer
from agent_tracer.storage import TraceStore

if TYPE_CHECKING:
    from agent_tracer.evals import CaseResult


def _money(value: float | None, unpriced: int = 0) -> str:
    text = "-" if value is None else f"${value:.4f}"
    return f"{text} (+{unpriced} unpriced)" if unpriced else text


def _tokens(input_tokens: int | None, output_tokens: int | None) -> str:
    if not input_tokens and not output_tokens:
        return "-"
    return f"{input_tokens or 0:,}/{output_tokens or 0:,}"


def _seconds(ms: float) -> str:
    return f"{ms / 1000:.2f}s" if ms >= 1000 else f"{ms:.0f}ms"


def _table(headers: list[str], rows: list[list[str]], right: set[int]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]

    def line(cells: list[str]) -> str:
        return "  ".join(
            cell.rjust(widths[i]) if i in right else cell.ljust(widths[i]) for i, cell in enumerate(cells)
        ).rstrip()

    return "\n".join([line(headers), *(line(r) for r in rows)])


def cmd_runs(store: TraceStore, limit: int) -> int:
    runs = store.runs(limit)
    if not runs:
        print("No runs recorded yet.")
        return 0
    rows = [
        [
            r["trace_id"][:12],
            r["name"],
            datetime.fromtimestamp(r["start_ns"] / 1e9).strftime("%Y-%m-%d %H:%M:%S"),
            _seconds(r["duration_ms"]),
            str(r["llm_calls"]),
            str(r["tool_calls"]),
            _tokens(r["input_tokens"], r["output_tokens"]),
            _money(r["cost_usd"], r["unpriced_calls"]),
            str(r["errors"]),
        ]
        for r in runs
    ]
    headers = ["RUN", "NAME", "STARTED", "DURATION", "LLM", "TOOLS", "TOKENS IN/OUT", "COST", "ERRORS"]
    print(_table(headers, rows, right={3, 4, 5, 6, 7, 8}))
    return 0


def _span_label(span: dict[str, Any]) -> str:
    parts = [span["name"]]
    if span["input_tokens"] or span["output_tokens"]:
        parts.append(f"[{_tokens(span['input_tokens'], span['output_tokens'])} tok]")
    if span["cost_usd"] is not None and span["operation"] != "invoke_agent":
        parts.append(_money(span["cost_usd"]))
    if span["status"] == "ERROR":
        parts.append(f"ERROR {span['error_type'] or ''}".rstrip())
    return " ".join(parts)


def cmd_show(store: TraceStore, trace_id: str) -> int:
    full_id = store.find_trace(trace_id)
    if full_id is None:
        print(f"No single run matches '{trace_id}'. Use more characters of the run id.", file=sys.stderr)
        return 1
    run = store.run(full_id)
    spans = store.spans(full_id)

    print(f"Run {full_id}  {run['name']}  ({run['service']})")
    print(
        f"{_seconds(run['duration_ms'])}  |  "
        f"{run['llm_calls']} LLM calls, {run['tool_calls']} tool calls  |  "
        f"tokens {_tokens(run['input_tokens'], run['output_tokens'])}  |  "
        f"cost {_money(run['cost_usd'], run['unpriced_calls'])}  |  errors {run['errors']}"
    )

    ids = {s["span_id"] for s in spans}
    children: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    for span in spans:
        children[span["parent_id"] if span["parent_id"] in ids else None].append(span)

    lines: list[list[str]] = []

    def walk(parent: str | None, depth: int) -> None:
        for span in children.get(parent, []):
            lines.append(["  " * depth + _span_label(span), _seconds(span["duration_ms"])])
            walk(span["span_id"], depth + 1)

    walk(None, 0)
    print("\nSpans")
    print(_table(["SPAN", "TIME"], lines, right={1}))

    agents = store.breakdown(full_id)
    if agents:
        rows = [
            [
                a["agent"],
                str(a["invocations"]),
                str(a["llm_calls"]),
                str(a["tool_calls"]),
                _tokens(a["input_tokens"], a["output_tokens"]),
                _money(a["cost_usd"], a["unpriced_calls"]),
                str(a["errors"]),
            ]
            for a in agents
        ]
        print("\nCost by agent")
        print(
            _table(
                ["AGENT", "RUNS", "LLM", "TOOLS", "TOKENS IN/OUT", "COST", "ERRORS"], rows, set(range(1, 7))
            )
        )

    scores = store.evaluations(full_id)
    if scores:
        rows = [[s["case_id"] or "-", s["metric"], _score(s["score"]), s["label"] or "-"] for s in scores]
        print("\nScores")
        print(_table(["CASE", "METRIC", "SCORE", "LABEL"], rows, right={2}))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    try:
        from agent_tracer.evals import METRICS, Judge, JudgeUnavailable, evaluate, load_cases
    except ImportError:
        print('Evaluation needs extra packages: pip install "agent-tracer[eval]"', file=sys.stderr)
        return 2
    if args.output and not Path(args.output).resolve().parent.is_dir():
        # Checked now, not after paying for the whole evaluation.
        print(f"Can't write {args.output}: that folder doesn't exist.", file=sys.stderr)
        return 2
    metrics = args.metrics.split(",") if args.metrics else list(METRICS)
    if unknown := sorted(set(metrics) - set(METRICS)):
        print(f"Unknown metric {', '.join(unknown)}. Choose from: {', '.join(METRICS)}", file=sys.stderr)
        return 2
    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2

    temperature = None if args.no_temperature else 0.0
    judge = Judge(args.model, base_url=args.base_url, temperature=temperature)
    agent_tracer.init(args.db, service_name="agent-tracer-eval", capture_content=args.capture_content)
    try:
        report = evaluate(judge, cases, metrics, name=Path(args.cases).stem, on_case=_print_case)
    except JudgeUnavailable as exc:
        print(f"Evaluation stopped: {exc}", file=sys.stderr)
        return 2
    finally:
        agent_tracer.shutdown()

    rows = [
        [name, _score(s["mean"]), str(s["scored"]), str(s["not_applicable"]), str(s["errors"])]
        for name, s in report.summary().items()
    ]
    print(f"\nSummary (judge: {judge.model})")
    print(_table(["METRIC", "MEAN", "SCORED", "N/A", "ERRORS"], rows, right={1, 2, 3, 4}))
    run = TraceStore(args.db).run(report.trace_id)
    if run:
        tokens = _tokens(run["input_tokens"], run["output_tokens"])
        cost = _money(run["cost_usd"], run["unpriced_calls"])
        print(
            f"\nJudging took {_seconds(run['duration_ms'])}, {run['llm_calls']} calls, {tokens} tok, {cost}"
        )
    print(f"Saved as run {report.trace_id[:12]}")
    if args.output:
        Path(args.output).write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Report written to {args.output}")
    # A judge that failed on some answers must not look like a clean evaluation.
    return 1 if report.errors else 0


def _score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _print_case(case: CaseResult) -> None:
    scores = "  ".join(f"{m.metric} {'ERROR' if m.error else _score(m.score)}" for m in case.metrics)
    print(f"{case.case_id}: {scores}", flush=True)
    for metric in case.metrics:
        if metric.error:
            print(f"    {metric.metric}: {metric.error}")
        for claim in metric.claims:
            if claim.verdict != "supported":
                print(f"    {metric.metric}: {claim.verdict.replace('_', ' ')}: {claim.text}")
            if claim.quote_found is False:
                print(f'    {metric.metric}: judge quoted text that is not in the documents: "{claim.quote}"')


def cmd_serve(db: str, host: str, port: int) -> int:
    try:
        import uvicorn

        from agent_tracer.api import create_app
    except ImportError:
        print('The API needs extra packages: pip install "agent-tracer[server]"', file=sys.stderr)
        return 1
    print(f"agent-tracer API on http://{host}:{port}  (OTLP endpoint: /v1/traces, docs: /docs)")
    uvicorn.run(create_app(db), host=host, port=port, log_level="warning")
    return 0


def cmd_dashboard(db: str, api: str | None, port: int) -> int:
    if importlib.util.find_spec("streamlit") is None:
        print('The dashboard needs extra packages: pip install "agent-tracer[dashboard]"', file=sys.stderr)
        return 1
    app = Path(__file__).parent / "dashboard" / "app.py"
    env = {**os.environ, "AGENT_TRACER_DB": str(Path(db).resolve())}
    if api:
        env["AGENT_TRACER_API"] = api
    print(f"agent-tracer dashboard on http://localhost:{port}")
    command = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(port)]
    command += ["--server.headless", "true", "--browser.gatherUsageStats", "false"]
    return subprocess.call(command, env=env)


def main(argv: list[str] | None = None) -> int:
    # Windows consoles often can't print every character. Show "?" instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(
        prog="agent-tracer", description="Inspect runs recorded by agent-tracer."
    )
    parser.add_argument("--db", default="agent_tracer.db", help="SQLite file (default: agent_tracer.db)")
    commands = parser.add_subparsers(dest="command", required=True)
    runs = commands.add_parser("runs", help="list recent runs")
    runs.add_argument("-n", "--limit", type=int, default=20, help="how many runs to show (default: 20)")
    show = commands.add_parser("show", help="span tree and per-agent cost for one run")
    show.add_argument("run_id", help="run id, or the first characters of it")
    evaluate = commands.add_parser("eval", help="score RAG answers with an LLM judge")
    evaluate.add_argument(
        "cases", help="JSONL file: id, question, answer, contexts, and optionally reference"
    )
    evaluate.add_argument("--model", required=True, help="judge model, e.g. gpt-4o-mini or llama3.2:3b")
    evaluate.add_argument(
        "--base-url",
        default="https://api.openai.com/v1",
        help="OpenAI-compatible endpoint, e.g. http://localhost:11434/v1 for Ollama",
    )
    evaluate.add_argument("--metrics", help="comma-separated; default: all of them")
    evaluate.add_argument("--output", help="also write the full results to this JSON file")
    evaluate.add_argument(
        "--capture-content",
        action="store_true",
        help="store claims, quotes and judge prompts in the database",
    )
    evaluate.add_argument(
        "--no-temperature", action="store_true", help="for judge models that reject the temperature setting"
    )
    serve = commands.add_parser("serve", help="start the OTLP ingest + query API")
    serve.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to accept remote agents")
    serve.add_argument("--port", type=int, default=4318, help="default: 4318, the standard OTLP/HTTP port")
    dashboard = commands.add_parser("dashboard", help="open the Streamlit dashboard")
    dashboard.add_argument(
        "--api", help="read from a running API (e.g. http://localhost:4318) instead of --db"
    )
    dashboard.add_argument("--port", type=int, default=8501, help="default: 8501")
    args = parser.parse_args(argv)

    if args.command == "eval":
        return cmd_eval(args)
    if args.command == "serve":
        return cmd_serve(args.db, args.host, args.port)
    if args.command == "dashboard":
        return cmd_dashboard(args.db, args.api, args.port)
    if not Path(args.db).exists():
        print(
            f"No trace database at {args.db}. Run your agent with agent_tracer.init() first.", file=sys.stderr
        )
        return 1
    store = TraceStore(args.db)
    if args.command == "runs":
        return cmd_runs(store, args.limit)
    return cmd_show(store, args.run_id)
