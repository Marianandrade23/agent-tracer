"""Command line: inspect recorded runs without opening a dashboard.

agent-tracer runs              # recent runs with tokens, cost and errors
agent-tracer show 3f9a1c       # span tree, per-agent cost and scores for one run
agent-tracer eval cases.jsonl  # score RAG answers with an LLM judge
agent-tracer label examples.jsonl --output mine.jsonl  # label examples by hand
agent-tracer calibrate mine.jsonl                      # compare the judge with those labels
agent-tracer gate report.json --baseline main.json     # fail if anything got worse
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import agent_tracer
from agent_tracer.gate import agent_stats
from agent_tracer.storage import TraceStore

if TYPE_CHECKING:
    from agent_tracer.evals import Agreement, CaseResult, Rating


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
        output = report.to_dict()
        if run:
            keys = ("duration_ms", "llm_calls", "input_tokens", "output_tokens", "cost_usd", "unpriced_calls")
            output["judging"] = {key: run[key] for key in keys}
        # What the agent itself cost, for `agent-tracer gate`. Only when answers name their run.
        trace_ids = [case.trace_id for case in cases if case.trace_id]
        output["agent"] = agent_stats(TraceStore(args.db), trace_ids) if trace_ids else None
        if trace_ids and output["agent"] is None:
            print(
                f"None of the {len(trace_ids)} runs named in {args.cases} are in {args.db}.", file=sys.stderr
            )
        Path(args.output).write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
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


def cmd_calibrate(args: argparse.Namespace) -> int:
    try:
        from agent_tracer.evals import Judge, JudgeUnavailable, agreement, calibrate, load_labels
    except ImportError:
        print('Calibration needs extra packages: pip install "agent-tracer[eval]"', file=sys.stderr)
        return 2
    if args.output and not Path(args.output).resolve().parent.is_dir():
        print(f"Can't write {args.output}: that folder doesn't exist.", file=sys.stderr)
        return 2
    judge = Judge(
        args.model, base_url=args.base_url, temperature=None if args.no_temperature else 0.0, timeout=300
    )
    agent_tracer.init(args.db, service_name="agent-tracer-calibrate")
    try:
        lines = load_labels(args.labels, args.split)
        ratings, trace_id = calibrate(judge, lines, name=Path(args.labels).stem)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    except JudgeUnavailable as exc:
        print(f"Calibration stopped: {exc}", file=sys.stderr)
        return 2
    finally:
        agent_tracer.shutdown()

    results = {kind: agreement(rated) for kind, rated in ratings.items()}
    print(f"Judge: {judge.model}")
    for kind, result in results.items():
        # Seeing the mistakes on test examples would tempt you to tune the prompts on them.
        _print_agreement(kind, result, ratings[kind], mistakes=args.split != "test")
    print(f"\nSaved as run {trace_id[:12]}")
    if args.output:
        report = {
            "judge": judge.model,
            "split": args.split,
            "trace_id": trace_id,
            "agreement": {kind: {**asdict(r), "accuracy": r.accuracy} for kind, r in results.items()},
        }
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report written to {args.output}")
    if args.min_kappa is not None:
        # An undefined kappa proves nothing, so it doesn't pass.
        low = [kind for kind, r in results.items() if r.kappa is None or r.kappa < args.min_kappa]
        if low:
            print(f"Below --min-kappa {args.min_kappa}: {', '.join(low)}", file=sys.stderr)
            return 1
    return 0


def _print_agreement(kind: str, result: Agreement, ratings: list[Rating], mistakes: bool) -> None:
    from agent_tracer.evals.calibration import ERROR, LABELS

    if result.low is not None:
        interval = f"95% interval {result.low:.2f} to {result.high:.2f}"
    else:
        interval = "too few disagreements to estimate an interval"
    kappa = "undefined" if result.kappa is None else f"{result.kappa:.2f}"
    print(f"\n{kind}: kappa {kappa} ({interval}), agreed on {result.agreed}/{result.items}")
    used = {r.got for r in ratings}
    columns = [*LABELS[kind], *([ERROR] if ERROR in used else [])]
    rows = [
        [label, *(str(result.confusion.get(label, {}).get(got, 0)) for got in columns)]
        for label in LABELS[kind]
    ]
    print(_table(["EXPECTED \\ GOT", *columns], rows, right=set(range(1, len(columns) + 1))))
    if kind == "claims":
        # The faithfulness score only looks at supported or not, so this is what it depends on.
        bad = [r for r in ratings if r.expected != "supported"]
        good = [r for r in ratings if r.expected == "supported"]
        caught = sum(r.got in ("contradicted", "not_found") for r in bad)
        alarms = sum(r.got in ("contradicted", "not_found") for r in good)
        print(f"Unsupported claims caught: {caught}/{len(bad)}. False alarms: {alarms}/{len(good)}.")
    if mistakes:
        for r in ratings:
            if r.expected != r.got:
                print(f"  - {r.text} [expected {r.expected}, got {r.got}]")


def cmd_label(args: argparse.Namespace) -> int:
    try:
        from agent_tracer.evals import agreement, load_labels
        from agent_tracer.evals.calibration import (
            LABELS,
            ClaimSet,
            compare,
            items,
            save_labels,
            without_labels,
        )
    except ImportError:
        print('Labelling needs extra packages: pip install "agent-tracer[eval]"', file=sys.stderr)
        return 2
    output = Path(args.output)
    if output.resolve() == Path(args.examples).resolve():
        print("--output must be a different file, so the original labels are kept.", file=sys.stderr)
        return 2
    try:
        original = load_labels(args.examples)
        blank = without_labels(original)
        mine = load_labels(output) if output.exists() else blank
        if without_labels(mine) != blank:
            raise ValueError(f"{output} has different examples than {args.examples}")
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2

    everything = list(items(mine))
    todo = [item for item in everything if item.label is None]
    # Mixed order, so the position in the file gives no hint about the label.
    random.Random(0).shuffle(todo)
    print("Existing labels are hidden. Use only the text shown. Type q to stop; progress is saved.")
    for item in todo:
        done = sum(other.label is not None for other in everything)
        print(f"\n[{done + 1}/{len(everything)}]")
        if isinstance(item.source, ClaimSet):
            for document in item.source.documents:
                print(f"  Document: {document}")
            print(f"  Claim:    {item.text}")
        else:
            print(f"  Question: {item.source.question}\n  Answer:   {item.source.answer}")
        options = LABELS[item.kind]
        prompt = "  ".join(f"{n}={label}" for n, label in enumerate(options, start=1))
        choice = ""
        while choice not in {"q", *(str(n) for n in range(1, len(options) + 1))}:
            try:
                choice = input(f"{prompt} > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                choice = "q"
        if choice == "q":
            break
        item.target.label = options[int(choice) - 1]
        try:
            save_labels(output, mine)
        except OSError as exc:
            print(f"Can't save {output}: {exc}", file=sys.stderr)
            return 2

    left = sum(item.label is None for item in everything)
    if left:
        print(f"\n{left} left. Run the same command to continue.")
        return 0
    print(f"\nAll {len(everything)} labelled in {output}")
    for kind, rated in compare(original, mine).items():
        print("\nYour labels against the ones in the examples file:", end="")
        _print_agreement(kind, agreement(rated), rated, mistakes=True)
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    from agent_tracer.gate import FAIL, Limits, compare, load_report, to_markdown

    try:
        limits = Limits(
            max_score_drop=args.max_score_drop,
            max_cost_increase=args.max_cost_increase / 100,
            max_tokens_increase=args.max_tokens_increase / 100,
            max_latency_increase=args.max_latency_increase / 100,
        )
        current = load_report(args.report)
        baseline = None
        if args.baseline and Path(args.baseline).exists():
            baseline = load_report(args.baseline)
        elif args.baseline and not args.allow_missing_baseline:
            print(
                f"No baseline at {args.baseline}. Pass --allow-missing-baseline for a first run.",
                file=sys.stderr,
            )
            return 2
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2

    try:
        result = compare(current, baseline, limits)
        markdown = to_markdown(result, current) if args.markdown else ""
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        # Exit 2, not 1: a report the gate can't read is not the same as a regression.
        print(f"Can't compare these reports: {exc!r}", file=sys.stderr)
        return 2
    rows = []
    for check in result.checks:
        mark = {"pass": "ok", "fail": "FAIL", "skip": "skip"}[check.status]
        values = [_gate_value(check.baseline), _gate_value(check.current)]
        rows.append(
            [
                check.name,
                *values,
                check.limit.replace("≤", "<="),
                mark + (f"  {check.note}" if check.note else ""),
            ]
        )
    print(_table(["CHECK", "BASELINE", "NOW", "LIMIT", "RESULT"], rows, right={1, 2}))
    for change in result.case_changes:
        print("  " + change.replace("\\", "").replace("→", "->"))
    if args.markdown:
        try:
            Path(args.markdown).write_text(markdown, encoding="utf-8")
        except OSError as exc:
            print(f"Can't write {args.markdown}: {exc}", file=sys.stderr)
            return 2
    if not result.has_baseline:
        print("\nNo baseline: only judge errors were checked.")
    if result.passed:
        print("\nQuality gate passed.")
        return 0
    failed = ", ".join(check.name for check in result.checks if check.status == FAIL)
    print(f"\nQuality gate failed: {failed}", file=sys.stderr)
    return 1


def _gate_value(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4g}" if abs(value) < 1 else f"{value:,.2f}"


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
    evaluate.add_argument("--metrics", help="comma-separated; default: all of them")
    evaluate.add_argument("--output", help="also write the full results to this JSON file")
    evaluate.add_argument(
        "--capture-content",
        action="store_true",
        help="store claims, quotes and judge prompts in the database",
    )
    label = commands.add_parser("label", help="label examples by hand, without seeing existing labels")
    label.add_argument("examples", help="JSONL file of claims with documents, or questions with answers")
    label.add_argument("--output", required=True, help="where your labels go; unfinished files are continued")
    calibrate = commands.add_parser("calibrate", help="measure how often the judge agrees with your labels")
    calibrate.add_argument("labels", help="JSONL file of labelled examples, e.g. from agent-tracer label")
    calibrate.add_argument("--split", help="only use examples with this split, e.g. dev or test")
    calibrate.add_argument("--output", help="also write the results to this JSON file")
    calibrate.add_argument("--min-kappa", type=float, help="fail if any kappa is lower than this")
    for command in (evaluate, calibrate):
        command.add_argument("--model", required=True, help="judge model, e.g. gpt-4o-mini or llama3.2:3b")
        command.add_argument(
            "--base-url",
            default="https://api.openai.com/v1",
            help="OpenAI-compatible endpoint, e.g. http://localhost:11434/v1 for Ollama",
        )
        command.add_argument(
            "--no-temperature",
            action="store_true",
            help="for judge models that reject the temperature setting",
        )
    gate = commands.add_parser("gate", help="fail if scores, cost or latency got worse than a baseline")
    gate.add_argument("report", help="report from agent-tracer eval --output")
    gate.add_argument("--baseline", help="an earlier report to compare with, e.g. from the main branch")
    gate.add_argument(
        "--allow-missing-baseline",
        action="store_true",
        help="if the baseline file doesn't exist, only check for judge errors",
    )
    gate.add_argument(
        "--max-score-drop", type=float, default=0.05, help="per metric, on a 0-1 scale (default: 0.05)"
    )
    for what, default in (("cost", 10), ("tokens", 10), ("latency", 25)):
        gate.add_argument(
            f"--max-{what}-increase",
            type=float,
            default=default,
            help=f"percent; {what} is per agent run"
            + (" (p95)" if what == "latency" else "")
            + f" (default: {default})",
        )
    gate.add_argument("--markdown", help="also write the result as a Markdown PR comment to this file")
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
    if args.command == "label":
        return cmd_label(args)
    if args.command == "calibrate":
        return cmd_calibrate(args)
    if args.command == "gate":
        return cmd_gate(args)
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
