"""Interactive Plotly chart builders for Agentic_BI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

SUPPORTED_CHART_TYPES = (
    "bar",
    "line",
    "area",
    "pie",
    "donut",
    "scatter",
    "histogram",
    "box",
    "heatmap",
)


def build_bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    color: str | None = None,
) -> go.Figure:
    """Create a clean interactive bar chart."""
    fig = px.bar(df, x=x, y=y, color=color, title=title, template="plotly_white")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_line_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    color: str | None = None,
) -> go.Figure:
    """Create a clean interactive line chart with markers."""
    fig = px.line(df, x=x, y=y, color=color, markers=True, title=title, template="plotly_white")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_area_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    color: str | None = None,
) -> go.Figure:
    """Create a clean interactive area chart."""
    fig = px.area(df, x=x, y=y, color=color, title=title, template="plotly_white")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_pie_chart(
    df: pd.DataFrame,
    names: str,
    values: str,
    title: str,
    hole: float = 0.4,
) -> go.Figure:
    """Create an interactive pie (hole=0.0) or donut (hole=0.4) chart."""
    fig = px.pie(df, names=names, values=values, title=title, hole=hole, template="plotly_white")
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_scatter_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    color: str | None = None,
) -> go.Figure:
    """Create an interactive scatter plot for correlation analysis."""
    fig = px.scatter(df, x=x, y=y, color=color, title=title, template="plotly_white")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_histogram_chart(
    df: pd.DataFrame,
    x: str,
    title: str,
    color: str | None = None,
    nbins: int = 20,
) -> go.Figure:
    """Create an interactive histogram for distribution analysis."""
    fig = px.histogram(df, x=x, color=color, nbins=nbins, title=title, template="plotly_white")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_box_chart(
    df: pd.DataFrame,
    x: str | None,
    y: str,
    title: str,
    color: str | None = None,
) -> go.Figure:
    """Create an interactive box plot for outlier and spread analysis."""
    fig = px.box(df, x=x, y=y, color=color, title=title, template="plotly_white")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_heatmap_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    title: str,
) -> go.Figure:
    """Create an interactive heatmap from a pivoted matrix of x, y, and numeric z."""
    if x not in df.columns or y not in df.columns or z not in df.columns:
        raise ValueError(f"Heatmap columns ({x}, {y}, {z}) must exist in DataFrame: {list(df.columns)}")
    pivot_df = df.copy()
    pivot_df[z] = pd.to_numeric(pivot_df[z], errors="coerce").astype("float64").fillna(0.0)
    matrix = pivot_df.pivot_table(index=y, columns=x, values=z, aggfunc="sum", fill_value=0.0)
    fig = px.imshow(matrix, text_auto=".2s", aspect="auto", title=title, template="plotly_white")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_chart(
    df: pd.DataFrame,
    chart_type: str,
    x: str,
    y: str = "",
    title: str = "",
    color: str | None = None,
    z: str | None = None,
) -> go.Figure:
    """Unified dispatcher supporting all core Data Analyst chart types."""
    ctype = chart_type.strip().lower()
    chart_title = title or f"{ctype.title()} Chart"

    if ctype == "bar":
        return build_bar_chart(df, x=x, y=y, title=chart_title, color=color)
    if ctype == "line":
        return build_line_chart(df, x=x, y=y, title=chart_title, color=color)
    if ctype == "area":
        return build_area_chart(df, x=x, y=y, title=chart_title, color=color)
    if ctype == "pie":
        return build_pie_chart(df, names=x, values=y, title=chart_title, hole=0.0)
    if ctype == "donut":
        return build_pie_chart(df, names=x, values=y, title=chart_title, hole=0.4)
    if ctype == "scatter":
        return build_scatter_chart(df, x=x, y=y, title=chart_title, color=color)
    if ctype == "histogram":
        return build_histogram_chart(df, x=x, title=chart_title, color=color)
    if ctype == "box":
        if y:
            return build_box_chart(df, x=x or None, y=y, title=chart_title, color=color)
        return build_box_chart(df, x=None, y=x, title=chart_title, color=color)
    if ctype == "heatmap":
        if not z:
            raise ValueError("Heatmap requires z (numeric value column) in addition to x and y.")
        return build_heatmap_chart(df, x=x, y=y, z=z, title=chart_title)

    raise ValueError(
        f"Unsupported chart_type '{chart_type}'. Supported types: {', '.join(SUPPORTED_CHART_TYPES)}."
    )


def build_forecast_chart(
    history: list[dict],
    forecast: list[dict],
    title: str = "Historical Trend & Forecast",
) -> go.Figure:
    """Plot historical values and dashed forecast projections."""
    hist_df = pd.DataFrame(history)
    fc_df = pd.DataFrame(forecast)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_df["period"],
            y=hist_df["value"],
            mode="lines+markers",
            name="Actual",
        )
    )
    if not fc_df.empty and not hist_df.empty:
        bridge_x = [hist_df["period"].iloc[-1]] + fc_df["period"].tolist()
        bridge_y = [hist_df["value"].iloc[-1]] + fc_df["predicted_value"].tolist()
        fig.add_trace(
            go.Scatter(
                x=bridge_x,
                y=bridge_y,
                mode="lines+markers",
                name="Forecast",
                line=dict(dash="dash"),
            )
        )
    fig.update_layout(title=title, template="plotly_white", margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_pareto_chart(
    pareto_rows: list[dict],
    entity_col: str,
    value_col: str,
    title: str = "Pareto (80/20) Concentration",
) -> go.Figure:
    """Create a dual-axis Pareto chart (bar value + cumulative share %)."""
    df = pd.DataFrame(pareto_rows)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df[entity_col], y=df[value_col], name=value_col))
    fig.add_trace(
        go.Scatter(
            x=df[entity_col],
            y=df["cum_share_pct"],
            mode="lines+markers",
            name="Cumulative %",
            yaxis="y2",
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        yaxis=dict(title=value_col),
        yaxis2=dict(title="Cumulative %", overlaying="y", side="right", range=[0, 105]),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig
