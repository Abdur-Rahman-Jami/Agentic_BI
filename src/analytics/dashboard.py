"""Sector-aware instant (<1s) Executive Dashboard KPIs and adaptive Plotly chart suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import plotly.graph_objects as go

from src.analytics.charts import (
    build_bar_chart,
    build_box_chart,
    build_forecast_chart,
    build_heatmap_chart,
    build_histogram_chart,
    build_line_chart,
    build_pareto_chart,
    build_pie_chart,
    build_scatter_chart,
)
from src.analytics.metrics import compute_growth_and_margins, compute_pareto, forecast_series
from src.config import settings

_DOMAIN_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "Healthcare & Clinical",
        ("patient", "admission", "diagnosis", "wait_time", "readmission", "readmitted", "hospital", "treatment", "length_of_stay", "billing"),
    ),
    (
        "HR & People Analytics",
        ("employee", "salary", "compensation", "attrition", "turnover", "tenure", "absenteeism", "hire_date", "payroll"),
    ),
    (
        "Manufacturing & Operations",
        ("defect", "scrap", "downtime", "yield", "oee", "machine", "production", "batch", "units_produced"),
    ),
    (
        "Sales, Marketing & SaaS",
        ("mrr", "arr", "churn", "cac", "ltv", "campaign", "clicks", "conversions", "leads", "subscription"),
    ),
    (
        "E-Commerce & Retail",
        ("order_id", "invoiceno", "invoice_no", "freight", "gmv", "review_score", "is_late_sla", "payment_value", "customer_unique_id", "cart"),
    ),
    (
        "Supply Chain & Logistics",
        ("shipment", "lead_time", "delivery_delay", "warehouse", "inventory", "stock", "supplier", "otif", "carrier"),
    ),
    (
        "Finance & FP&A",
        ("revenue", "income", "cogs", "expenses", "profit", "margin", "budget", "cash_flow", "ebitda", "ebit"),
    ),
]


def detect_dataset_domain(columns: list[str]) -> str:
    """Classify a dataset into a Power BI business sector from its column names."""
    joined = " ".join(c.lower() for c in columns)
    best_domain = "General Business Analytics"
    best_score = 0
    for domain, keywords in _DOMAIN_RULES:
        score = sum(1 for kw in keywords if kw in joined)
        if score > best_score:
            best_score = score
            best_domain = domain
    return best_domain


def _safe_rate_pct(series: pd.Series) -> float | None:
    """Compute a percentage rate (0..100) from 0/1 numeric, boolean, or yes/no/late/churned strings."""
    cleaned = series.dropna()
    if cleaned.empty:
        return None
    if pd.api.types.is_bool_dtype(cleaned):
        return float(cleaned.mean() * 100)
    if pd.api.types.is_numeric_dtype(cleaned):
        vals = set(cleaned.unique().tolist())
        if vals.issubset({0, 1, 0.0, 1.0}):
            return float(cleaned.mean() * 100)
        return None
    lower = cleaned.astype(str).str.strip().str.lower()
    positives = {"yes", "true", "1", "late", "churned", "attrited", "readmitted", "defect"}
    if lower.isin(positives | {"no", "false", "0", "on time", "active", "retained"}).all():
        return float(lower.isin(positives).mean() * 100)
    return None


def _rate_binary_series(series: pd.Series) -> pd.Series:
    """Convert a binary/categorical flag column to 0/1 float for period/category grouping."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    lower = series.astype(str).str.strip().str.lower()
    positives = {"yes", "true", "1", "late", "churned", "attrited", "readmitted", "defect"}
    return lower.isin(positives).astype(float)


def _find_col(cols_lower: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    return next((cols_lower[k] for k in candidates if k in cols_lower), None)


def _fmt_currency_or_num(val: float, is_currency: bool) -> str:
    return f"${val:,.0f}" if is_currency else f"{val:,.1f}"


def _build_domain_kpis(
    domain: str,
    df: pd.DataFrame,
    cols_lower: dict[str, str],
    primary: str,
    primary_metric: str | None,
    cost_col: str | None,
    order_col: str | None,
    entity_col: str | None,
    cat_col: str | None,
    rate_col: str | None,
    is_currency_metric: bool,
) -> list[dict[str, str]]:
    """Build 4–8 crisp, sector-specific KPI cards from the loaded dataset."""
    kpis: list[dict[str, str]] = []
    completeness = float(df.notna().mean().mean() * 100)
    review_col = _find_col(cols_lower, ("review_score", "rating", "csat", "nps"))
    wait_col = _find_col(cols_lower, ("wait_time_mins", "wait_time", "length_of_stay", "delivery_delay_days", "lead_time"))

    if domain == "E-Commerce & Retail" and primary_metric:
        rev_sum = float(pd.to_numeric(df[primary_metric], errors="coerce").sum())
        cost_sum = float(pd.to_numeric(df[cost_col], errors="coerce").sum()) if cost_col else 0.0
        has_freight = bool(cost_col and "freight" in cost_col.lower())
        total_gmv = (rev_sum + cost_sum) if has_freight else rev_sum
        total_orders = int(df[order_col].nunique()) if order_col else int(len(df))
        aov = (total_gmv / total_orders) if total_orders else 0.0

        kpis.append({"label": "Total GMV" if has_freight else "Total Revenue", "value": f"${total_gmv:,.0f}"})
        kpis.append({"label": "Total Orders", "value": f"{total_orders:,}"})
        kpis.append({"label": "Avg Order Value (AOV)", "value": f"${aov:,.2f}"})

        if entity_col:
            uniq_cust = int(df[entity_col].nunique())
            kpis.append({"label": "Unique Customers", "value": f"{uniq_cust:,}"})
            if order_col and uniq_cust > 0:
                repeat_cnt = int((df.groupby(entity_col)[order_col].nunique() > 1).sum())
                kpis.append({"label": "Repeat Retention", "value": f"{repeat_cnt / uniq_cust * 100:.2f}%"})

        if rate_col:
            if order_col:
                ord_flags = (
                    df.assign(_flag=_rate_binary_series(df[rate_col]))
                    .groupby(order_col)["_flag"]
                    .max()
                    .dropna()
                )
                if not ord_flags.empty:
                    late_pct = float(ord_flags.mean() * 100)
                    kpis.append({"label": "Late Delivery (Order)", "value": f"{late_pct:.2f}%"})
            else:
                pct = _safe_rate_pct(df[rate_col])
                if pct is not None:
                    kpis.append({"label": rate_col.replace("_", " ").title(), "value": f"{pct:.2f}%"})

        if review_col:
            rev_numeric = pd.to_numeric(df[review_col], errors="coerce")
            if order_col:
                avg_rev = float(df.assign(_rev=rev_numeric).groupby(order_col)["_rev"].mean().dropna().mean())
            else:
                avg_rev = float(rev_numeric.mean())
            if pd.notna(avg_rev):
                kpis.append({"label": "Avg Review Score", "value": f"{avg_rev:.2f} / 5"})

        if cost_col:
            net_pct = ((rev_sum - cost_sum) / rev_sum * 100) if rev_sum else 0.0
            kpis.append({"label": "Freight Cost" if has_freight else "Total Cost", "value": f"${cost_sum:,.0f}"})
            if len(kpis) < 8:
                kpis.append({"label": "Net After Freight" if has_freight else "Gross Margin", "value": f"{net_pct:.1f}%"})
        return kpis[:8]

    if domain == "Finance & FP&A" and primary_metric:
        rev_sum = float(pd.to_numeric(df[primary_metric], errors="coerce").sum())
        avg_val = float(pd.to_numeric(df[primary_metric], errors="coerce").mean())
        kpis.append({"label": "Primary Table", "value": f"{primary} ({len(df):,} rows)"})
        kpis.append({"label": f"Total {primary_metric.replace('_', ' ').title()}", "value": f"${rev_sum:,.0f}"})
        if cost_col:
            cost_sum = float(pd.to_numeric(df[cost_col], errors="coerce").sum())
            gp = rev_sum - cost_sum
            gm_pct = (gp / rev_sum * 100) if rev_sum else 0.0
            kpis.append({"label": "Total Cost / COGS", "value": f"${cost_sum:,.0f}"})
            kpis.append({"label": "Gross Profit", "value": f"${gp:,.0f}"})
            kpis.append({"label": "Gross Margin", "value": f"{gm_pct:.1f}%"})
        kpis.append({"label": "Avg Transaction", "value": f"${avg_val:,.2f}"})
        if entity_col:
            kpis.append({"label": "Unique Accounts", "value": f"{int(df[entity_col].nunique()):,}"})
        kpis.append({"label": "Data Completeness", "value": f"{completeness:.1f}%"})
        return kpis[:8]

    if domain == "HR & People Analytics":
        headcount = int(df[entity_col].nunique()) if entity_col else int(len(df))
        kpis.append({"label": "Headcount", "value": f"{headcount:,}"})
        if primary_metric:
            s = pd.to_numeric(df[primary_metric], errors="coerce")
            kpis.append({"label": f"Total {primary_metric.replace('_', ' ').title()}", "value": _fmt_currency_or_num(float(s.sum()), is_currency_metric)})
            kpis.append({"label": f"Avg {primary_metric.replace('_', ' ').title()}", "value": f"${float(s.mean()):,.0f}" if is_currency_metric else f"{float(s.mean()):,.1f}"})
            kpis.append({"label": f"Median {primary_metric.replace('_', ' ').title()}", "value": f"${float(s.median()):,.0f}" if is_currency_metric else f"{float(s.median()):,.1f}"})
        if rate_col:
            pct = _safe_rate_pct(df[rate_col])
            if pct is not None:
                kpis.append({"label": "Attrition Rate" if "attrit" in rate_col.lower() else rate_col.replace("_", " ").title(), "value": f"{pct:.1f}%"})
        if cat_col:
            kpis.append({"label": f"{cat_col.replace('_', ' ').title()}s", "value": f"{int(df[cat_col].nunique()):,}"})
        kpis.append({"label": "Data Completeness", "value": f"{completeness:.1f}%"})
        return kpis[:8]

    if domain == "Healthcare & Clinical":
        kpis.append({"label": "Total Admissions", "value": f"{len(df):,}"})
        if entity_col:
            kpis.append({"label": "Unique Patients", "value": f"{int(df[entity_col].nunique()):,}"})
        if primary_metric:
            s = pd.to_numeric(df[primary_metric], errors="coerce")
            kpis.append({"label": f"Total {primary_metric.replace('_', ' ').title()}", "value": _fmt_currency_or_num(float(s.sum()), is_currency_metric)})
            kpis.append({"label": f"Avg {primary_metric.replace('_', ' ').title()}", "value": _fmt_currency_or_num(float(s.mean()), is_currency_metric)})
        if wait_col:
            avg_w = float(pd.to_numeric(df[wait_col], errors="coerce").mean())
            if pd.notna(avg_w):
                kpis.append({"label": f"Avg {wait_col.replace('_', ' ').title()}", "value": f"{avg_w:,.1f}"})
        if rate_col:
            pct = _safe_rate_pct(df[rate_col])
            if pct is not None:
                kpis.append({"label": "Readmission Rate" if "readmi" in rate_col.lower() else rate_col.replace("_", " ").title(), "value": f"{pct:.1f}%"})
        kpis.append({"label": "Data Completeness", "value": f"{completeness:.1f}%"})
        return kpis[:8]

    # Supply Chain, Sales/SaaS, Manufacturing, or General Business Analytics
    kpis.append({"label": "Primary Table", "value": f"{primary} ({len(df):,} rows)"})
    if entity_col:
        kpis.append({"label": f"Unique {entity_col.replace('_', ' ').title()}", "value": f"{int(df[entity_col].nunique()):,}"})
    if primary_metric:
        s = pd.to_numeric(df[primary_metric], errors="coerce")
        kpis.append({"label": f"Total {primary_metric.replace('_', ' ').title()}", "value": _fmt_currency_or_num(float(s.sum()), is_currency_metric)})
        kpis.append({"label": f"Avg {primary_metric.replace('_', ' ').title()}", "value": f"${float(s.mean()):,.2f}" if is_currency_metric else f"{float(s.mean()):,.2f}"})
        kpis.append({"label": f"Median {primary_metric.replace('_', ' ').title()}", "value": f"${float(s.median()):,.2f}" if is_currency_metric else f"{float(s.median()):,.2f}"})
    if wait_col and wait_col != primary_metric:
        avg_w = float(pd.to_numeric(df[wait_col], errors="coerce").mean())
        if pd.notna(avg_w):
            kpis.append({"label": f"Avg {wait_col.replace('_', ' ').title()}", "value": f"{avg_w:,.1f}"})
    if rate_col:
        pct = _safe_rate_pct(df[rate_col])
        if pct is not None:
            kpis.append({"label": rate_col.replace("_", " ").title(), "value": f"{pct:.1f}%"})
    kpis.append({"label": "Data Completeness", "value": f"{completeness:.1f}%"})
    return kpis[:8]


def build_auto_dashboard(
    db_path: str | Path | None = None,
    primary_table: str | None = None,
    filters: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Generate sector-aware KPIs and an adaptive Data Analyst Plotly chart suite (no LLM required)."""
    target_db = Path(db_path) if db_path else settings.duckdb_path
    if not target_db.exists():
        return {"domain": "None", "kpis": [], "charts": [], "chart_map": {}, "summary_text": "None", "filter_options": {}}

    with duckdb.connect(str(target_db), read_only=True) as conn:
        tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall()]
        if not tables:
            return {"domain": "None", "kpis": [], "charts": [], "chart_map": {}, "summary_text": "None", "filter_options": {}}

        if primary_table and primary_table in tables:
            primary = primary_table
        else:
            preferred = (
                "sla_sales_retention_view",
                "sales",
                "olist_order_items_dataset",
                "olist_order_payments_dataset",
            )
            primary = next((name for name in preferred if name in tables), tables[0])
        df = conn.execute(f'SELECT * FROM "{primary}" LIMIT 150000').df()

    if df.empty:
        return {"domain": "None", "kpis": [], "charts": [], "chart_map": {}, "summary_text": "None", "filter_options": {}}

    domain = detect_dataset_domain(df.columns.tolist())
    cols_lower = {c.lower(): c for c in df.columns}
    num_all = df.select_dtypes(include="number").columns.tolist()
    non_id_nums = [c for c in num_all if not c.lower().endswith("_id") and c.lower() not in {"id", "is_late_sla", "zip_code_prefix"}]

    primary_metric = _find_col(
        cols_lower,
        (
            "revenue",
            "sales",
            "amount",
            "total_sales",
            "payment_value",
            "gmv",
            "price",
            "unitprice",
            "total_amount",
            "mrr",
            "arr",
            "billing_amount",
            "billing",
            "salary",
            "compensation",
            "units_produced",
            "stock_units",
            "production",
        ),
    ) or (non_id_nums[0] if non_id_nums else (num_all[0] if num_all else None))

    cost_col = _find_col(cols_lower, ("cogs", "cost", "freight_cost", "freight_value", "expenses", "spend"))
    order_col = _find_col(cols_lower, ("order_id", "invoiceno", "invoice_no", "transaction_id", "shipment_id", "admission_id"))
    entity_col = _find_col(
        cols_lower,
        (
            "customer_unique_id",
            "customer_id",
            "customerid",
            "customer_name",
            "employee_id",
            "patient_id",
            "account_id",
            "seller_id",
            "supplier_id",
            "machine_id",
            "client",
            "account",
        ),
    )
    period_col = _find_col(cols_lower, ("order_month", "quarter", "month", "year", "order_date", "admission_date", "date")) or next(
        (c for c in df.columns if any(t in c.lower() for t in ("date", "timestamp", "month", "year"))),
        None,
    )
    cat_col = _find_col(
        cols_lower,
        (
            "category",
            "product_category_name_english",
            "product_category_name",
            "department",
            "diagnosis",
            "payment_type",
            "region",
            "customer_state",
            "country",
            "segment",
            "warehouse",
            "supplier",
            "machine",
            "product",
        ),
    )
    if cat_col is None:
        obj_cols = df.select_dtypes(exclude="number").columns.tolist()
        cat_col = next(
            (
                c for c in obj_cols
                if c != period_col and c != order_col and c != entity_col and 2 <= df[c].nunique(dropna=True) <= 30
            ),
            None,
        )

    rate_col = _find_col(
        cols_lower,
        ("is_late_sla", "late_delivery", "attrition", "churn", "churned", "readmitted", "readmission", "is_defect", "defect"),
    )
    region_col = _find_col(
        cols_lower,
        ("region", "customer_state", "state", "country", "warehouse", "location"),
    )

    # Build Power BI-style slicer options dynamically before applying active filters
    filter_options: dict[str, list[str]] = {}
    if period_col:
        year_series = df[period_col].astype(str).str.extract(r"(\d{4})", expand=False).dropna()
        if not year_series.empty:
            years = sorted(year_series.unique().tolist())[:30]
            if years:
                filter_options["Year"] = years
        else:
            periods = sorted(df[period_col].dropna().astype(str).unique().tolist())[:30]
            if periods:
                filter_options[period_col] = periods
    if region_col and region_col != cat_col:
        regions = sorted(df[region_col].dropna().astype(str).unique().tolist())[:60]
        if regions:
            filter_options[region_col] = regions
    if cat_col:
        cats = sorted(df[cat_col].dropna().astype(str).unique().tolist())[:100]
        if cats:
            filter_options[cat_col] = cats

    # Apply active slicers (skipping "All" or empty selections)
    if filters:
        filtered = df.copy()
        for f_key, f_val in filters.items():
            if not f_val or str(f_val) == "All":
                continue
            if f_key == "Year" and period_col:
                extracted = filtered[period_col].astype(str).str.extract(r"(\d{4})", expand=False)
                filtered = filtered[extracted == str(f_val)]
            elif f_key in filtered.columns:
                filtered = filtered[filtered[f_key].astype(str) == str(f_val)]
        df = filtered
        if df.empty:
            return {
                "domain": domain,
                "kpis": [],
                "charts": [],
                "chart_map": {},
                "summary_text": "No rows match selected filters.",
                "filter_options": filter_options,
            }

    is_currency_metric = bool(
        primary_metric
        and any(k in primary_metric.lower() for k in ("revenue", "sales", "amount", "price", "gmv", "mrr", "arr", "salary", "compensation", "billing", "cost", "profit"))
    )

    kpis = _build_domain_kpis(
        domain=domain,
        df=df,
        cols_lower=cols_lower,
        primary=primary,
        primary_metric=primary_metric,
        cost_col=cost_col,
        order_col=order_col,
        entity_col=entity_col,
        cat_col=cat_col,
        rate_col=rate_col,
        is_currency_metric=is_currency_metric,
    )

    charts: list[tuple[str, go.Figure]] = []
    if primary_metric:
        work_df = df.copy()
        work_df[primary_metric] = pd.to_numeric(work_df[primary_metric], errors="coerce")
        metric_title = primary_metric.replace("_", " ").title()

        # Auto-bucket fine-grained timestamps into YYYY-MM months
        period_use_col = period_col
        period_df = work_df
        if period_col and work_df[period_col].nunique(dropna=True) > 24:
            parsed_dt = pd.to_datetime(work_df[period_col], errors="coerce")
            if parsed_dt.notna().sum() >= 2:
                period_df = work_df.copy()
                period_df["_period_bucket"] = parsed_dt.dt.to_period("M").astype(str)
                period_df = period_df[period_df["_period_bucket"] != "NaT"]
                period_use_col = "_period_bucket"

        if period_use_col:
            gm = compute_growth_and_margins(
                period_df,
                period_col=period_use_col,
                revenue_col=primary_metric,
                cogs_col=cost_col if cost_col and cost_col != primary_metric else None,
            )
            gm_df = pd.DataFrame(gm["table"])
            if not gm_df.empty:
                period_label = "Month" if period_use_col in {"_period_bucket", "order_month"} else period_use_col.replace("_", " ").title()
                trend_name = "Revenue Trend" if primary_metric.lower() in {"revenue", "price", "payment_value", "sales"} else f"{metric_title} Trend"
                charts.append(
                    (
                        trend_name,
                        build_line_chart(gm_df, x=period_use_col, y=primary_metric, title=f"{metric_title} Trend by {period_label}"),
                    )
                )
                if "gross_margin_pct" in gm_df.columns:
                    margin_title = (
                        f"Net Margin After Freight (%) by {period_label}"
                        if cost_col and "freight" in cost_col.lower()
                        else f"Gross Margin (%) by {period_label}"
                    )
                    charts.append(
                        (
                            "Margin by Period",
                            build_bar_chart(gm_df, x=period_use_col, y="gross_margin_pct", title=margin_title),
                        )
                    )

        # Sector Rate Chart (e.g., SLA Late %, Attrition %, Readmission %, Churn %, Defect %)
        if rate_col and (period_use_col or cat_col):
            rate_group = cat_col if (not period_use_col or domain in {"HR & People Analytics", "Healthcare & Clinical"}) else period_use_col
            if rate_group:
                rate_df = (period_df if rate_group == period_use_col else work_df).copy()
                rate_df["_rate_flag"] = _rate_binary_series(rate_df[rate_col]) * 100.0
                r_agg = rate_df.groupby(rate_group, as_index=False)["_rate_flag"].mean().sort_values(rate_group if rate_group == period_use_col else "_rate_flag", ascending=(rate_group == period_use_col)).head(12)
                if not r_agg.empty:
                    r_title = rate_col.replace("_", " ").title()
                    charts.append(
                        (
                            f"{r_title} Rate",
                            build_bar_chart(r_agg, x=rate_group, y="_rate_flag", title=f"{r_title} (%) by {rate_group.replace('_', ' ').title()}"),
                        )
                    )

        top_cats: list[str] = []
        if cat_col:
            cat_df = work_df.groupby(cat_col, as_index=False)[primary_metric].sum().sort_values(primary_metric, ascending=False).head(10)
            top_cats = cat_df[cat_col].tolist()
            charts.append(
                (
                    "Category Breakdown",
                    build_bar_chart(cat_df, x=cat_col, y=primary_metric, title=f"Top {metric_title} by {cat_col.replace('_', ' ').title()}"),
                )
            )
            charts.append(
                (
                    "Revenue Share (Donut)" if primary_metric.lower() in {"revenue", "price", "payment_value", "sales"} else f"{metric_title} Share (Donut)",
                    build_pie_chart(
                        cat_df,
                        names=cat_col,
                        values=primary_metric,
                        title=f"{metric_title} Share (Top 10 {cat_col.replace('_', ' ').title()})",
                        hole=0.4,
                    ),
                )
            )

        if cat_col and period_use_col:
            try:
                hm_df = period_df[period_df[cat_col].isin(top_cats)] if top_cats else period_df
                unique_periods = sorted(hm_df[period_use_col].dropna().astype(str).unique().tolist())
                if len(unique_periods) > 12:
                    hm_df = hm_df[hm_df[period_use_col].astype(str).isin(unique_periods[-12:])]
                charts.append(
                    (
                        "Category x Period Heatmap",
                        build_heatmap_chart(
                            hm_df,
                            x=period_use_col,
                            y=cat_col,
                            z=primary_metric,
                            title=f"{metric_title} Heatmap ({cat_col.replace('_', ' ').title()} × Period)",
                        ),
                    )
                )
            except Exception:  # noqa: BLE001
                pass

        if entity_col and work_df[entity_col].nunique(dropna=True) >= 3:
            pareto = compute_pareto(work_df, entity_col=entity_col, value_col=primary_metric)
            if pareto["table"]:
                pareto_name = "Customer Pareto (80/20)" if "customer" in entity_col.lower() else f"{entity_col.replace('_', ' ').title()} Pareto (80/20)"
                charts.append(
                    (
                        pareto_name,
                        build_pareto_chart(
                            pareto["table"][:15],
                            entity_col=entity_col,
                            value_col=primary_metric,
                            title=f"Top {entity_col} Pareto ({pareto['entities_for_threshold']}/{pareto['total_entities']} = 80%)",
                        ),
                    )
                )

        # Downsample large tables (>4,000 rows) for snappy raw-row Plotly rendering
        raw_plot_df = work_df.sample(n=4000, random_state=42) if len(work_df) > 4000 else work_df
        dist_name = "Revenue Distribution" if primary_metric.lower() in {"revenue", "price", "payment_value", "sales"} else f"{metric_title} Distribution"
        charts.append(
            (
                dist_name,
                build_histogram_chart(raw_plot_df, x=primary_metric, title=f"{metric_title} Distribution (Histogram)"),
            )
        )
        box_df = raw_plot_df[raw_plot_df[cat_col].isin(top_cats)] if (cat_col and top_cats) else raw_plot_df
        out_name = "Revenue Outliers by Category" if primary_metric.lower() in {"revenue", "price", "payment_value", "sales"} else f"{metric_title} Outliers"
        charts.append(
            (
                out_name,
                build_box_chart(
                    box_df,
                    x=cat_col,
                    y=primary_metric,
                    title=f"{metric_title} Outliers" + (f" by {cat_col.replace('_', ' ').title()}" if cat_col else ""),
                    color=cat_col,
                ),
            )
        )

        # Correlation scatter plot
        num_cols = raw_plot_df.select_dtypes(include="number").columns.tolist()
        x_scatter = _find_col(
            cols_lower,
            ("freight_cost", "freight_value", "discount_pct", "units_sold", "quantity", "delivery_delay_days", "years_exp", "wait_time_mins", "cogs"),
        )
        if x_scatter is None or x_scatter == primary_metric:
            x_scatter = next((c for c in num_cols if c != primary_metric and c != "is_late_sla"), None)
        if x_scatter:
            scatter_df = box_df if (cat_col and top_cats) else raw_plot_df
            charts.append(
                (
                    "Correlation Scatter",
                    build_scatter_chart(
                        scatter_df,
                        x=x_scatter,
                        y=primary_metric,
                        title=f"{metric_title} vs {x_scatter.replace('_', ' ').title()}",
                        color=cat_col if (cat_col and top_cats) else None,
                    ),
                )
            )

        if period_use_col and period_df[period_use_col].nunique(dropna=True) >= 2:
            try:
                fc = forecast_series(period_df, period_col=period_use_col, value_col=primary_metric, steps=2)
                fc_name = "Revenue Forecast" if primary_metric.lower() in {"revenue", "price", "payment_value", "sales"} else f"{metric_title} Forecast"
                charts.append(
                    (
                        fc_name,
                        build_forecast_chart(fc["history"], fc["forecast"], title=f"{metric_title} Forecast"),
                    )
                )
            except Exception:  # noqa: BLE001
                pass

    chart_map = {name: fig for name, fig in charts}
    kpi_summary = ", ".join(f"{k['label']}: {k['value']}" for k in kpis)
    visual_names = ", ".join(chart_map.keys()) if chart_map else "None"
    summary_text = f"Detected Sector -> {domain}\nKPIs -> {kpi_summary}\nAvailable Pre-Computed Visuals -> {visual_names}"
    return {
        "domain": domain,
        "kpis": kpis,
        "charts": charts,
        "chart_map": chart_map,
        "summary_text": summary_text,
        "filter_options": filter_options,
    }
