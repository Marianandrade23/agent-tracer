"""Plotly figures for the dashboard.

Colors come from a validated categorical palette (checked for colorblind separation
in light and dark mode). Light mode has three slots below 3:1 contrast, so every
span is also named on the axis and the dashboard offers a table view.
Errors use the reserved status red, always together with a text label.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go

from agent_tracer.dashboard.data import CATEGORIES

LIGHT: dict[str, Any] = {
    "series": {"Run": "#257de0", "Agent": "#f47230", "LLM call": "#00b894", "Tool": "#f2a600"},
    "other": "#8c8c8c",
    "single": "#257de0",
    "text": "#191919",
    "muted": "#666666",
    "grid": "#e8e8e8",
    "surface": "#ffffff",
    "critical": "#dc3c3d",
}
DARK: dict[str, Any] = {
    "series": {"Run": "#338ced", "Agent": "#e76624", "LLM call": "#00a888", "Tool": "#d28e05"},
    "other": "#6e6e6e",
    "single": "#338ced",
    "text": "#efefef",
    "muted": "#9c9c9c",
    "grid": "#2e2e2e",
    "surface": "#191919",
    "critical": "#dc3c3d",
}


def _layout(fig: go.Figure, theme: dict[str, Any], height: int, legend: bool) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 24, "t": 36 if legend else 12, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": theme["text"], "size": 13},
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0, "title": None},
        hoverlabel={"bgcolor": theme["surface"], "bordercolor": theme["grid"], "font_color": theme["text"]},
        barcornerradius=4,
    )
    axis = {
        "gridcolor": theme["grid"],
        "zeroline": False,
        "linecolor": theme["grid"],
        "color": theme["muted"],
        # Grow the margins to fit tick labels (span names, $ values) instead of clipping them.
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def waterfall(df: pd.DataFrame, theme: dict[str, Any]) -> go.Figure:
    """Timeline of one run: one bar per span, nested spans indented under their parent."""
    fig = go.Figure()
    total = max(float((df["offset_ms"] + df["duration_ms"]).max()), 1.0)
    # Very short spans still get a visible, hoverable bar.
    widths = df["duration_ms"].clip(lower=total * 0.004)
    for category in CATEGORIES:
        part = df[df["category"] == category]
        if part.empty:
            continue
        cost = part["cost_usd"].map(lambda v: "-" if pd.isna(v) else f"${v:.4f}")
        tokens = part["tokens"].map(lambda v: "-" if pd.isna(v) else f"{int(v):,}")
        fig.add_trace(
            go.Bar(
                name=category,
                orientation="h",
                y=part["row"],
                base=part["offset_ms"],
                x=widths[part.index],
                width=0.62,  # thin bars with a visible gap between rows
                marker={"color": theme["series"].get(category, theme["other"]), "line": {"width": 0}},
                customdata=list(
                    zip(part["name"], part["offset_ms"], part["duration_ms"], tokens, cost, strict=True)
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "starts at +%{customdata[1]:,.0f} ms, takes %{customdata[2]:,.0f} ms<br>"
                    "tokens %{customdata[3]} · cost %{customdata[4]}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    # Failed spans: a red outline drawn as its own layer (so the legend swatches stay
    # clean), always with a text label, because status color never carries meaning alone.
    failed = df[df["error"]]
    if not failed.empty:
        fig.add_trace(
            go.Bar(
                name="Error",
                showlegend=False,
                hoverinfo="skip",
                orientation="h",
                y=failed["row"],
                base=failed["offset_ms"],
                x=widths[failed.index],
                width=0.62,
                marker={"color": "rgba(0,0,0,0)", "line": {"color": theme["critical"], "width": 2.5}},
                text=[f"⚠ error {t or ''}".rstrip() for t in failed["error_type"]],
                textposition="outside",
                textfont={"color": theme["text"]},
                cliponaxis=False,
            )
        )
    fig.update_xaxes(title={"text": "milliseconds since the run started", "font": {"color": theme["muted"]}})
    fig.update_layout(barmode="overlay")
    fig = _layout(fig, theme, height=90 + 30 * len(df), legend=True)

    # Plotly right-aligns axis labels, which hides indentation. Draw the span names as
    # left-aligned annotations in a margin sized to fit them, so nesting stays visible.
    names = [
        ("   " * (depth - 1) + "└ " if depth else "") + name
        for name, depth in zip(df["name"], df["depth"], strict=True)
    ]
    label_px = int(max(len(n) for n in names) * 7.4) + 24
    fig.update_yaxes(
        tickmode="array", tickvals=df["row"], showticklabels=False, automargin=False, autorange="reversed"
    )
    fig.update_yaxes(showgrid=False)
    fig.update_layout(
        margin_l=label_px,
        annotations=[
            {
                "xref": "paper",
                "yref": "y",
                "x": 0,
                "y": row,
                "xanchor": "left",
                "xshift": -label_px + 6,
                "text": name,
                "showarrow": False,
                "font": {"color": theme["text"], "size": 13},
            }
            for row, name in zip(df["row"], names, strict=True)
        ],
    )
    return fig


def cost_by_agent(agents: list[dict[str, Any]], theme: dict[str, Any]) -> go.Figure:
    """Horizontal bars, most expensive agent on top, value labelled on each bar."""
    df = pd.DataFrame(agents).sort_values("cost_usd", ascending=False)
    fig = go.Figure(
        go.Bar(
            orientation="h",
            y=df["agent"],
            x=df["cost_usd"],
            marker={"color": theme["single"]},
            text=[
                f"${v:.4f}" + (" + unpriced" if u else "")
                for v, u in zip(df["cost_usd"], df["unpriced_calls"], strict=True)
            ],
            textposition="outside",
            textfont={"color": theme["text"]},
            cliponaxis=False,
            customdata=list(
                zip(df["llm_calls"], df["tool_calls"], df["input_tokens"] + df["output_tokens"], strict=True)
            ),
            hovertemplate=(
                "<b>%{y}</b><br>cost $%{x:.4f}<br>%{customdata[0]} LLM calls · %{customdata[1]} tool calls"
                "<br>%{customdata[2]:,} tokens<extra></extra>"
            ),
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False, color=theme["text"])
    # Leave room past the longest bar for its value label.
    fig.update_xaxes(showticklabels=False, showgrid=False, range=[0, max(df["cost_usd"].max(), 1e-9) * 1.3])
    fig.update_layout(bargap=0.4)
    return _layout(fig, theme, height=60 + 40 * len(df), legend=False)


def over_time(df: pd.DataFrame, column: str, theme: dict[str, Any], value_format: str) -> go.Figure:
    """One measure per run over time (single series, so the chart title names it; no legend)."""
    data = df.dropna(subset=[column]).sort_values("started")
    fig = go.Figure(
        go.Scatter(
            x=data["started"],
            y=data[column],
            mode="lines+markers",
            line={"color": theme["single"], "width": 2},
            marker={"color": theme["single"], "size": 8, "line": {"color": theme["surface"], "width": 2}},
            customdata=list(zip(data["name"], data["run_id"], strict=True)),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>%{y:" + value_format + "}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1, spikecolor=theme["muted"])
    fig.update_yaxes(rangemode="tozero", tickprefix="$" if value_format.startswith("$") else "")
    return _layout(fig, theme, height=260, legend=False)
