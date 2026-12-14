"""Command line: inspect recorded runs without opening a dashboard.

agent-tracer runs              # recent runs with tokens, cost and errors
agent-tracer show 3f9a1c       # span tree and per-agent cost for one run
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_tracer.storage import TraceStore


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
    return 0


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
    parser = argparse.ArgumentParser(
        prog="agent-tracer", description="Inspect runs recorded by agent-tracer."
    )
    parser.add_argument("--db", default="agent_tracer.db", help="SQLite file (default: agent_tracer.db)")
    commands = parser.add_subparsers(dest="command", required=True)
    runs = commands.add_parser("runs", help="list recent runs")
    runs.add_argument("-n", "--limit", type=int, default=20, help="how many runs to show (default: 20)")
    show = commands.add_parser("show", help="span tree and per-agent cost for one run")
    show.add_argument("run_id", help="run id, or the first characters of it")
    serve = commands.add_parser("serve", help="start the OTLP ingest + query API")
    serve.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to accept remote agents")
    serve.add_argument("--port", type=int, default=4318, help="default: 4318, the standard OTLP/HTTP port")
    dashboard = commands.add_parser("dashboard", help="open the Streamlit dashboard")
    dashboard.add_argument(
        "--api", help="read from a running API (e.g. http://localhost:4318) instead of --db"
    )
    dashboard.add_argument("--port", type=int, default=8501, help="default: 8501")
    args = parser.parse_args(argv)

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
