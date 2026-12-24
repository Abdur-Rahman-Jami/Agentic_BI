"""LangChain tools and trace recorder for SQL, RAG, analytics, forecasting, and charts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from langchain_core.tools import tool

from src.analytics.charts import (
    SUPPORTED_CHART_TYPES,
    build_chart,
    build_forecast_chart,
    build_pareto_chart,
)
from src.analytics.metrics import compute_growth_and_margins, compute_pareto, forecast_series
from src.analytics.sql_guard import execute_safe_sql
from src.ingestion.unstructured import LocalVectorStore


@dataclass
class TraceRecorder:
    """Collects SQL queries, RAG citations, Python outputs, and Plotly charts during one agent run."""

    sql_traces: list[dict[str, Any]] = field(default_factory=list)
    rag_traces: list[dict[str, Any]] = field(default_factory=list)
    analytics_traces: list[dict[str, Any]] = field(default_factory=list)
    charts: list[go.Figure] = field(default_factory=list)


def build_agent_tools(
    recorder: TraceRecorder,
    db_path: str | Path | None = None,
    vector_store: LocalVectorStore | None = None,
    precomputed_charts: dict[str, go.Figure] | None = None,
) -> list[Any]:
    """Create run-scoped BI tools bound to the provided TraceRecorder, DuckDB, and Qdrant."""

    @tool
    def query_sql(sql: str) -> str:
        """Execute a read-only DuckDB SQL query (SELECT/WITH/SHOW/DESCRIBE) and return JSON rows.
        Always inspect the schema before querying. If an error occurs, fix the SQL and retry."""
        result = execute_safe_sql(sql, db_path=db_path, max_rows=100)
        recorder.sql_traces.append(result)
        return json.dumps(result, default=str)

    @tool
    def search_docs(query: str, top_k: int = 4) -> str:
        """Search uploaded PDF documents and reports using semantic vector search.
        Returns top matching chunks with source filename and relevance score."""
        if vector_store is None:
            out = {"ok": False, "hits": [], "message": "No vector store initialized."}
            recorder.rag_traces.append(out)
            return json.dumps(out)
        hits = vector_store.search(query, top_k=top_k)
        out = {"ok": True, "query": query, "hits": hits}
        recorder.rag_traces.append(out)
        return json.dumps(out, default=str)

    @tool
    def analyze_growth_margins(sql: str, period_col: str, revenue_col: str, cogs_col: str = "") -> str:
        """Run a SQL query to fetch period data, then deterministically compute growth % and gross margin %."""
        res = execute_safe_sql(sql, db_path=db_path, max_rows=500)
        recorder.sql_traces.append(res)
        if not res["ok"]:
            return json.dumps(res)
        df = pd.DataFrame(res["rows"])
        if df.empty:
            return json.dumps({"ok": False, "error": "Query returned 0 rows."})
        try:
            out = compute_growth_and_margins(df, period_col=period_col, revenue_col=revenue_col, cogs_col=cogs_col or None)
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"ok": False, "error": str(exc), "available_columns": list(df.columns)})
        recorder.analytics_traces.append({"tool": "analyze_growth_margins", "result": out})
        return json.dumps(out, default=str)

    @tool
    def analyze_pareto(sql: str, entity_col: str, value_col: str) -> str:
        """Run a SQL query and deterministically compute 80/20 Pareto concentration across entities."""
        res = execute_safe_sql(sql, db_path=db_path, max_rows=500)
        recorder.sql_traces.append(res)
        if not res["ok"]:
            return json.dumps(res)
        df = pd.DataFrame(res["rows"])
        if df.empty:
            return json.dumps({"ok": False, "error": "Query returned 0 rows."})
        try:
            out = compute_pareto(df, entity_col=entity_col, value_col=value_col)
            recorder.analytics_traces.append({"tool": "analyze_pareto", "result": out})
            if out.get("table"):
                fig = build_pareto_chart(out["table"][:15], entity_col=entity_col, value_col=value_col)
                recorder.charts.append(fig)
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"ok": False, "error": str(exc), "available_columns": list(df.columns)})
        return json.dumps(out, default=str)

    @tool
    def forecast_metric(sql: str, period_col: str, value_col: str, steps: int = 2) -> str:
        """Run a SQL query for historical time-series data and forecast future periods using statsmodels."""
        res = execute_safe_sql(sql, db_path=db_path, max_rows=500)
        recorder.sql_traces.append(res)
        if not res["ok"]:
            return json.dumps(res)
        df = pd.DataFrame(res["rows"])
        if df.empty:
            return json.dumps({"ok": False, "error": "Query returned 0 rows."})
        try:
            out = forecast_series(df, period_col=period_col, value_col=value_col, steps=steps)
            recorder.analytics_traces.append({"tool": "forecast_metric", "result": out})
            fig = build_forecast_chart(out["history"], out["forecast"], title=f"Forecast: {value_col} by {period_col}")
            recorder.charts.append(fig)
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"ok": False, "error": str(exc), "available_columns": list(df.columns)})
        return json.dumps(out, default=str)

    @tool
    def create_chart(
        sql: str,
        chart_type: str,
        x_col: str,
        y_col: str = "",
        title: str = "Chart",
        color_col: str = "",
        z_col: str = "",
    ) -> str:
        """Execute a read-only SQL query and render an interactive Plotly chart.
        Supported chart_type values: 'bar', 'line', 'area', 'pie', 'donut', 'scatter', 'histogram', 'box', 'heatmap'.
        Note: 'histogram' only requires x_col; 'heatmap' requires x_col, y_col, and numeric z_col."""
        res = execute_safe_sql(sql, db_path=db_path, max_rows=500)
        recorder.sql_traces.append(res)
        if not res["ok"]:
            return json.dumps(res)
        df = pd.DataFrame(res["rows"])
        if df.empty:
            return json.dumps({"ok": False, "error": "Query returned 0 rows."})
        try:
            fig = build_chart(
                df,
                chart_type=chart_type,
                x=x_col,
                y=y_col,
                title=title,
                color=color_col or None,
                z=z_col or None,
            )
        except Exception as exc:  # noqa: BLE001
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "available_columns": list(df.columns),
                    "supported_chart_types": list(SUPPORTED_CHART_TYPES),
                }
            )
        recorder.charts.append(fig)
        return json.dumps(
            {"ok": True, "chart_type": chart_type, "chart_created": title, "rows_plotted": len(df), "data": res["rows"][:20]},
            default=str,
        )

    def _chart_title(fig: go.Figure) -> str:
        layout = getattr(fig, "layout", None)
        title_obj = getattr(layout, "title", None)
        return str(getattr(title_obj, "text", "") or "").strip().lower()

    def _append_unique(fig: go.Figure) -> bool:
        title = _chart_title(fig)
        if title and any(_chart_title(existing) == title for existing in recorder.charts):
            return False
        recorder.charts.append(fig)
        return True

    @tool
    def get_precomputed_visual(visual_name: str) -> str:
        """Attach one or more pre-computed dashboard charts to the response without re-running SQL.
        Pass 'all' to attach every pre-computed chart, or pass comma-separated visual names
        (e.g., 'Revenue Trend, Margin by Period, Category Breakdown')."""
        if not precomputed_charts:
            return json.dumps({"ok": False, "error": "No precomputed visuals available."})

        raw = visual_name.strip()
        if raw.lower() == "all":
            attached = [k for k, fig in precomputed_charts.items() if _append_unique(fig)]
            return json.dumps(
                {
                    "ok": True,
                    "visuals_attached": attached,
                    "total_charts_now": len(recorder.charts),
                    "message": "Attached all precomputed dashboard charts.",
                }
            )

        requested = [part.strip() for part in raw.split(",") if part.strip()]
        attached: list[str] = []
        missing: list[str] = []
        for item in requested:
            needle = item.lower()
            matched_key = next((k for k in precomputed_charts if k.lower() == needle), None)
            if matched_key is None:
                matched_key = next((k for k in precomputed_charts if needle in k.lower() or k.lower() in needle), None)
            if matched_key is None:
                missing.append(item)
            else:
                _append_unique(precomputed_charts[matched_key])
                attached.append(matched_key)

        if not attached:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"Visual(s) not found: {', '.join(missing)}.",
                    "available_visuals": list(precomputed_charts.keys()),
                }
            )
        return json.dumps(
            {
                "ok": True,
                "visuals_attached": attached,
                "missing": missing,
                "message": "Attached precomputed chart(s) to response.",
            }
        )

    return [
        query_sql,
        search_docs,
        analyze_growth_margins,
        analyze_pareto,
        forecast_metric,
        create_chart,
        get_precomputed_visual,
    ]
