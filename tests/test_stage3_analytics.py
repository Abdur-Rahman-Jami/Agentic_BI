"""Stage 3 tests: SQL guardrails, deterministic financial math, forecasting, and Plotly charts."""

from pathlib import Path

import pandas as pd

from src.analytics.charts import (
    SUPPORTED_CHART_TYPES,
    build_bar_chart,
    build_chart,
    build_forecast_chart,
    build_pareto_chart,
)
from src.analytics.metrics import (
    compute_growth_and_margins,
    compute_pareto,
    detect_anomalies_zscore,
    forecast_series,
)
from src.analytics.sql_guard import execute_safe_sql, validate_read_only_sql
from src.ingestion.sample_bundle import create_sample_bundle
from src.ingestion.structured import ingest_tabular_file


def test_sql_guard_blocks_mutations_and_allows_select(tmp_path: Path):
    """Read-only validator blocks DROP/DELETE/INSERT/multi-statement and allows SELECT/WITH."""
    assert validate_read_only_sql("SELECT * FROM sales LIMIT 5")[0] is True
    assert validate_read_only_sql("WITH q AS (SELECT 1 AS a) SELECT * FROM q;")[0] is True
    assert validate_read_only_sql("SELECT * FROM sales WHERE category = 'Import' AND region = 'Call'")[0] is True

    for bad in [
        "DROP TABLE sales",
        "DELETE FROM sales WHERE 1=1",
        "INSERT INTO sales VALUES (1)",
        "SELECT 1; DROP TABLE sales",
        "",
    ]:
        ok, _ = validate_read_only_sql(bad)
        assert ok is False

    bundle = create_sample_bundle(tmp_path / "sample")
    db_path = tmp_path / "guard.duckdb"
    ingest_tabular_file(bundle["sales_csv"], db_path=db_path)

    res_ok = execute_safe_sql("SELECT quarter, ROUND(SUM(revenue), 2) AS total_rev FROM sales GROUP BY quarter ORDER BY quarter", db_path=db_path)
    assert res_ok["ok"] is True
    assert res_ok["row_count"] == 4

    res_err = execute_safe_sql("SELECT nonexistent_col FROM sales", db_path=db_path)
    assert res_err["ok"] is False
    assert "nonexistent_col" in res_err["error"]


def test_metrics_forecast_and_charts(tmp_path: Path):
    """Growth/margin, Pareto, z-score anomalies, statsmodels forecast, and Plotly charts work deterministically."""
    bundle = create_sample_bundle(tmp_path / "sample")
    sales_df = pd.read_csv(bundle["sales_csv"])

    gm = compute_growth_and_margins(sales_df, period_col="quarter", revenue_col="revenue", cogs_col="cogs")
    assert gm["periods"] == 4
    q3 = [r for r in gm["table"] if r["quarter"] == "2025-Q3"][0]
    q1 = [r for r in gm["table"] if r["quarter"] == "2025-Q1"][0]
    assert q3["gross_margin_pct"] < q1["gross_margin_pct"]

    pareto = compute_pareto(sales_df, entity_col="customer_id", value_col="revenue")
    assert 1 <= pareto["total_entities"] <= 20
    assert pareto["entities_for_threshold"] < pareto["total_entities"]

    # Inject a clear outlier to test z-score anomaly detection
    anomaly_df = sales_df[["revenue"]].copy()
    anomaly_df.loc[0, "revenue"] = 999999.0
    anom = detect_anomalies_zscore(anomaly_df, value_col="revenue", threshold=2.0)
    assert anom["anomaly_count"] >= 1

    fc = forecast_series(sales_df, period_col="quarter", value_col="revenue", steps=2)
    assert len(fc["forecast"]) == 2

    # Verify Plotly figures build cleanly for all supported chart types
    fig_bar = build_bar_chart(pd.DataFrame(gm["table"]), x="quarter", y="revenue", title="Revenue by Quarter")
    fig_fc = build_forecast_chart(fc["history"], fc["forecast"])
    fig_pareto = build_pareto_chart(pareto["table"][:10], entity_col="customer_id", value_col="revenue")
    assert len(fig_bar.data) >= 1
    assert len(fig_fc.data) == 2
    assert len(fig_pareto.data) == 2

    for ctype in SUPPORTED_CHART_TYPES:
        if ctype == "histogram":
            fig = build_chart(sales_df, chart_type=ctype, x="revenue", title=ctype)
        elif ctype == "heatmap":
            fig = build_chart(sales_df, chart_type=ctype, x="quarter", y="category", z="revenue", title=ctype)
        elif ctype in {"scatter"}:
            fig = build_chart(sales_df, chart_type=ctype, x="units_sold", y="revenue", title=ctype)
        elif ctype in {"pie", "donut", "bar", "line", "area"}:
            agg_df = sales_df.groupby("category", as_index=False)["revenue"].sum()
            fig = build_chart(agg_df, chart_type=ctype, x="category", y="revenue", title=ctype)
        else:  # box
            fig = build_chart(sales_df, chart_type=ctype, x="category", y="revenue", title=ctype)
        assert len(fig.data) >= 1
