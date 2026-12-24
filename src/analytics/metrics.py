"""Deterministic business & financial math tools (growth, margins, Pareto, anomalies, forecasting)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def compute_growth_and_margins(
    df: pd.DataFrame,
    period_col: str,
    revenue_col: str,
    cogs_col: str | None = None,
) -> dict[str, Any]:
    """Aggregate revenue (and optional COGS/margin) by period with period-over-period growth %."""
    agg_cols = {revenue_col: "sum"}
    if cogs_col and cogs_col in df.columns:
        agg_cols[cogs_col] = "sum"

    grouped = df.groupby(period_col, as_index=False).agg(agg_cols).sort_values(period_col)
    grouped["revenue_growth_pct"] = (grouped[revenue_col].pct_change() * 100).round(2)

    if cogs_col and cogs_col in grouped.columns:
        grouped["gross_profit"] = (grouped[revenue_col] - grouped[cogs_col]).round(2)
        grouped["gross_margin_pct"] = (
            (grouped["gross_profit"] / grouped[revenue_col].replace(0, np.nan)) * 100
        ).round(2)

    return {
        "periods": len(grouped),
        "table": grouped.to_dict(orient="records"),
    }


def compute_pareto(
    df: pd.DataFrame,
    entity_col: str,
    value_col: str,
    threshold_pct: float = 80.0,
) -> dict[str, Any]:
    """Compute 80/20 Pareto concentration across entities."""
    grouped = (
        df.groupby(entity_col, as_index=False)[value_col]
        .sum()
        .sort_values(value_col, ascending=False)
        .reset_index(drop=True)
    )
    total = float(grouped[value_col].sum())
    if total == 0:
        return {"total": 0.0, "entities_for_threshold": 0, "total_entities": len(grouped), "table": []}

    grouped["share_pct"] = (grouped[value_col] / total * 100).round(2)
    grouped["cum_share_pct"] = grouped["share_pct"].cumsum().round(2)

    within = grouped[grouped["cum_share_pct"] <= threshold_pct]
    count_needed = min(len(within) + 1, len(grouped))

    return {
        "total": round(total, 2),
        "threshold_pct": threshold_pct,
        "entities_for_threshold": int(count_needed),
        "total_entities": int(len(grouped)),
        "table": grouped.to_dict(orient="records"),
    }


def detect_anomalies_zscore(
    df: pd.DataFrame,
    value_col: str,
    threshold: float = 2.0,
) -> dict[str, Any]:
    """Flag statistical outliers in a numeric column using |z-score| >= threshold."""
    series = pd.to_numeric(df[value_col], errors="coerce").dropna()
    if len(series) < 3 or float(series.std(ddof=0)) == 0.0:
        return {"anomaly_count": 0, "anomalies": []}

    z_scores = np.abs(stats.zscore(series))
    mask = z_scores >= threshold
    outlier_idx = series.index[mask]
    outliers = df.loc[outlier_idx].copy()
    outliers["z_score"] = np.round(z_scores[mask], 2)

    return {
        "anomaly_count": int(len(outliers)),
        "threshold": threshold,
        "anomalies": outliers.to_dict(orient="records"),
    }


def forecast_series(
    df: pd.DataFrame,
    period_col: str,
    value_col: str,
    steps: int = 2,
) -> dict[str, Any]:
    """Forecast future periods using Holt-Winters Exponential Smoothing (or linear fallback)."""
    grouped = df.groupby(period_col, as_index=False)[value_col].sum().sort_values(period_col)
    values = grouped[value_col].astype(float).values
    periods = grouped[period_col].astype(str).tolist()

    if len(values) < 2:
        raise ValueError("Need at least 2 historical periods to generate a forecast.")

    method = "exponential_smoothing"
    if len(values) >= 4:
        try:
            model = ExponentialSmoothing(values, trend="add", seasonal=None, initialization_method="estimated")
            fit = model.fit(optimized=True)
            preds = fit.forecast(steps)
        except Exception:  # noqa: BLE001
            method = "linear_trend"
            x = np.arange(len(values))
            slope, intercept = np.polyfit(x, values, 1)
            preds = np.array([slope * (len(values) + i) + intercept for i in range(steps)])
    else:
        method = "linear_trend"
        x = np.arange(len(values))
        slope, intercept = np.polyfit(x, values, 1)
        preds = np.array([slope * (len(values) + i) + intercept for i in range(steps)])

    forecast_rows = [
        {"period": f"Forecast+{i + 1}", "predicted_value": round(float(val), 2)}
        for i, val in enumerate(preds)
    ]

    return {
        "method": method,
        "history": [{"period": p, "value": round(float(v), 2)} for p, v in zip(periods, values)],
        "forecast": forecast_rows,
    }
