"""LangGraph agent workflow with SQL self-correction and evidence guardrails."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Annotated, Any, Sequence, TypedDict

import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.agent.llm_factory import get_llm
from src.agent.tools import TraceRecorder, build_agent_tools
from src.analytics.charts import build_chart
from src.analytics.dashboard import build_auto_dashboard
from src.ingestion.structured import format_schema_for_prompt, profile_duckdb_tables
from src.ingestion.unstructured import LocalVectorStore

SYSTEM_PROMPT_TEMPLATE = """You are Agentic_BI, an expert Business Intelligence and Financial Analyst AI running inside a live interactive Streamlit + Plotly web UI.

You have access to structured tables in DuckDB and unstructured documents (PDFs/reports) in Qdrant.
Current DuckDB Schema:
{schema_text}

Indexed PDF Sources: {doc_sources}

Pre-Computed Dashboard Summary:
{precomputed_summary}

Rules:
1. NEVER invent or estimate numbers. Always use `query_sql` or the deterministic analytics tools (`analyze_growth_margins`, `analyze_pareto`, `forecast_metric`) for any calculation.
2. Use `search_docs` whenever the user asks *why* something happened, asks about operational/management context, or references PDF reports.
3. If a tool returns an error, inspect the error message and available columns/schema, fix your arguments, and retry.
4. You ARE in a live visual UI that renders Plotly charts directly for the user. Supported chart types: `bar`, `line`, `area`, `pie`, `donut`, `scatter`, `histogram`, `box`, `heatmap` (plus `pareto` via `analyze_pareto` and `forecast` via `forecast_metric`). Whenever the user asks for a chart, graph, plot, or visualization, ALWAYS choose the chart type requested (or ALL relevant charts for broad/multi-topic questions covering revenue, cost, lowest/highest, or "out of all") and call `get_precomputed_visual(visual_name)`—passing a single name, comma-separated names, or `"all"` to attach every pre-computed chart—or `create_chart(...)` for custom charts. NEVER say "text-based environment" or "cannot display charts", NEVER output ANY code blocks (`python`, `json`, `sql`, or triple-backtick blocks) in your answer (exact SQL is already shown separately in the "How I got this" panel), NEVER paste raw tool JSON outputs (such as `{{"chart_type": ..., "data": [...]}}`), and NEVER write markdown images `![...](...)` or `data:image/png;base64` strings. Deliver only interactive charts/diagrams (via tools) and concise executive text or Markdown tables.
5. Evidence Guardrail: If neither DuckDB nor Qdrant contains relevant data to answer the question, clearly state "Not enough evidence in the loaded data to answer this" and explain what is missing.
6. Adapt your terminology, metrics, and recommendations to the **Detected Sector** shown in Pre-Computed Dashboard Summary (e.g., E-Commerce GMV/AOV/SLA/retention, HR attrition/compensation, Healthcare readmission/billing, Finance margins), and present analytical answers in a concise **Data Analyst Format**:
   - **Executive Summary:** 1–2 sentence headline finding.
   - **Key Metrics:** compact Markdown table or bulleted numbers.
   - **Drivers & Evidence:** SQL findings + cited PDF filenames when relevant.
   - **Recommendations:** 1–3 actionable business next steps.
"""

_CHART_INTENT_KEYWORDS = (
    "chart",
    "plot",
    "graph",
    "visual",
    "visualization",
    "visualise",
    "visualize",
    "diagram",
    "bar",
    "line",
    "area",
    "pie",
    "donut",
    "scatter",
    "histogram",
    "distribution",
    "box",
    "outlier",
    "heatmap",
    "matrix",
    "share",
    "pareto",
    "forecast",
    "trend",
    "breakdown",
)
_REFUSAL_PHRASES = (
    "text-based environment",
    "cannot be displayed",
    "can't display",
    "cannot display",
    "provide you with the code",
    "here is the code",
    "here's the code",
    "following python code",
    "following code",
    "run it in your local",
    "run this code",
    "python code to generate",
    "code to create",
    "code to generate",
    "matplotlib",
    "seaborn",
)
_PLOT_CODE_MARKERS = ("import ", "plt.", "px.", "go.", "sns.", "matplotlib", "plotly", "seaborn", "df.plot")
_TOOL_JSON_MARKERS = ('"chart_type"', '"chart_created"', '"rows_plotted"', '"visuals_attached"')
_STOP_WORDS = {
    "the",
    "for",
    "and",
    "with",
    "from",
    "that",
    "this",
    "show",
    "give",
    "make",
    "plot",
    "chart",
    "graph",
    "visual",
    "visualization",
    "visualize",
    "visualise",
    "create",
    "generate",
    "using",
    "please",
    "about",
}


_ALL_CHARTS_PHRASES = (
    "all charts",
    "every chart",
    "every possible chart",
    "all visuals",
    "all graphs",
    "full dashboard",
    "out of all",
)
_SINGLE_CHART_MARKERS = (
    "a pie chart",
    "a donut chart",
    "a bar chart",
    "a line chart",
    "an area chart",
    "a scatter plot",
    "a scatter chart",
    "a histogram",
    "a box plot",
    "a heatmap",
)


def _chart_title(fig: Any) -> str:
    layout = getattr(fig, "layout", None)
    title_obj = getattr(layout, "title", None)
    return str(getattr(title_obj, "text", "") or "").strip().lower()


def _append_unique_chart(recorder: TraceRecorder, fig: Any) -> bool:
    title = _chart_title(fig)
    if title and any(_chart_title(existing) == title for existing in recorder.charts):
        return False
    recorder.charts.append(fig)
    return True


def _select_precomputed_charts(question: str, chart_map: dict[str, Any]) -> list[Any]:
    """Select one, multiple, or all matching pre-computed charts based on question intent."""
    if not chart_map:
        return []
    q = question.lower()
    if any(phrase in q for phrase in _ALL_CHARTS_PHRASES):
        return list(chart_map.values())

    priority_rules = [
        (("forecast", "predict", "future", "next"), ("Revenue Forecast",)),
        (("pareto", "80/20", "concentration", "top customer"), ("Customer Pareto (80/20)",)),
        (("heatmap", "matrix", "compare", "comparison"), ("Category x Period Heatmap",)),
        (("pie", "donut", "share", "proportion", "split", "mix", "percentage split"), ("Revenue Share (Donut)",)),
        (("scatter", "correlation", "relationship", "vs ", "discount"), ("Correlation Scatter",)),
        (("histogram", "distribution", "spread", "frequency"), ("Revenue Distribution",)),
        (("box", "outlier", "quartile", "lower", "lowest", "highest", "min", "max"), ("Revenue Outliers by Category",)),
        (("cost", "cogs", "margin", "profit", "expense"), ("Margin by Period", "Correlation Scatter")),
        (("category", "region", "segment", "breakdown", "lower", "lowest"), ("Category Breakdown", "Category x Period Heatmap")),
        (("trend", "revenue", "sales", "quarter", "area"), ("Revenue Trend",)),
    ]

    selected_keys: list[str] = []
    for kws, keys in priority_rules:
        if any(k in q for k in kws):
            for key in keys:
                if key in chart_map and key not in selected_keys:
                    selected_keys.append(key)

    # Dynamic dataset-agnostic matching for custom uploaded CSV/Excel chart names
    # (e.g., "salary Distribution", "salary by department", "salary vs years_exp")
    if not selected_keys:
        tokens = [
            tok for tok in re.findall(r"[a-z0-9_]+", q)
            if len(tok) >= 3 and tok not in _STOP_WORDS
        ]
        # Prefer chart-type synonym matches first
        synonym_checks = [
            (("distribution", "histogram", "spread"), "distribution"),
            (("scatter", "correlation", "vs ", "relationship"), " vs "),
            (("bar", "breakdown", "compare", "by "), " by "),
        ]
        for kws, substr in synonym_checks:
            if any(k in q for k in kws):
                for key in chart_map:
                    if substr in key.lower() and key not in selected_keys:
                        selected_keys.append(key)
        # Also match meaningful column/entity tokens directly against chart keys
        for key in chart_map:
            kl = key.lower()
            if any(tok in kl for tok in tokens) and key not in selected_keys:
                selected_keys.append(key)

    if not selected_keys:
        return [next(iter(chart_map.values()))]

    # Honor explicit single-chart requests (e.g., "show me a pie chart of revenue share by category")
    if any(marker in q for marker in _SINGLE_CHART_MARKERS) and not any(
        w in q for w in ("cost", "cogs", "margin", "lower", "lowest", "every", "multiple")
    ):
        return [chart_map[selected_keys[0]]]

    return [chart_map[k] for k in selected_keys]


def _infer_chart_type(question: str, x_col: str) -> str:
    """Infer the best Plotly chart type from the user's question."""
    q = question.lower()
    if "donut" in q:
        return "donut"
    if "pie" in q or "share" in q:
        return "pie"
    if "area" in q:
        return "area"
    if "scatter" in q or "correlation" in q:
        return "scatter"
    if "histogram" in q or "distribution" in q:
        return "histogram"
    if "box" in q or "outlier" in q:
        return "box"
    if any(w in q or w in x_col.lower() for w in ("trend", "forecast", "quarter", "date", "month", "line")):
        return "line"
    return "bar"


def _contains_plotting_code(text: str) -> bool:
    """Detect closed or truncated Python plotting code blocks in an LLM reply."""
    lower = text.lower()
    if "```python" in lower:
        return True
    for block in re.findall(r"```[\s\S]*?```", text):
        bl = block.lower()
        if any(m in bl for m in _PLOT_CODE_MARKERS):
            return True
    return False


def _strip_plotting_code(answer: str) -> str:
    """Remove Python plotting code blocks (closed or truncated) and code-intro filler lines."""
    # Strip closed python fenced blocks
    cleaned = re.sub(r"```python[\s\S]*?```", "", answer, flags=re.IGNORECASE)
    # Strip any other closed fenced block containing plotting keywords
    def _drop_plot_block(match: re.Match[str]) -> str:
        block = match.group(0)
        return "" if any(m in block.lower() for m in _PLOT_CODE_MARKERS) else block

    cleaned = re.sub(r"```[\s\S]*?```", _drop_plot_block, cleaned)
    # Strip unclosed/truncated ```python block at the end of a stopped/truncated reply
    cleaned = re.sub(r"```python[\s\S]*$", "", cleaned, flags=re.IGNORECASE)
    kept_lines = [
        line
        for line in cleaned.splitlines()
        if not any(p in line.lower() for p in _REFUSAL_PHRASES)
        and "apologize" not in line.lower()
        and "you can run" not in line.lower()
    ]
    summary = "\n".join(line for line in kept_lines if line.strip()).strip()
    return summary


def _strip_tool_json_echoes(answer: str) -> str:
    """Remove echoed raw chart/tool JSON payloads (closed or truncated) from final LLM text."""
    def _drop_tool_json_block(match: re.Match[str]) -> str:
        block = match.group(0)
        return "" if any(m in block for m in _TOOL_JSON_MARKERS) else block

    # 1. Closed fenced blocks containing tool JSON markers
    cleaned = re.sub(r"```[\s\S]*?```", _drop_tool_json_block, answer)
    # 2. Unclosed/truncated fenced block containing tool JSON markers
    unclosed_match = re.search(r"```(?:json)?[\s\S]*$", cleaned, flags=re.IGNORECASE)
    if unclosed_match and any(m in unclosed_match.group(0) for m in _TOOL_JSON_MARKERS):
        cleaned = cleaned[: unclosed_match.start()]
    # 3. Bare JSON object echoing tool output (closed or truncated to end of string)
    if any(m in cleaned for m in _TOOL_JSON_MARKERS):
        cleaned = re.sub(
            r"\{\s*\"(?:chart_type|chart_created|rows_plotted|visuals_attached)\"[\s\S]*$",
            "",
            cleaned,
        )
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _strip_all_code_blocks(answer: str) -> str:
    """Unconditionally remove all fenced code blocks (closed or truncated) and code-intro filler lines."""
    # 1. Strip all closed triple-backtick blocks (python, json, sql, or untagged)
    cleaned = re.sub(r"```[\s\S]*?```", "", answer)
    # 2. Strip any unclosed/truncated triple-backtick block to end of string
    cleaned = re.sub(r"```[\s\S]*$", "", cleaned)
    # 3. Strip bare tool JSON echoes
    cleaned = _strip_tool_json_echoes(cleaned)
    # 4. Drop filler lines that only introduce code blocks
    code_intro_phrases = (
        "here is the code",
        "here's the code",
        "following python code",
        "following code",
        "provide you with the code",
        "you can run",
    )
    kept_lines = [
        line
        for line in cleaned.splitlines()
        if not any(p in line.lower() for p in code_intro_phrases)
    ]
    cleaned = "\n".join(kept_lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _attach_fallback_chart_if_needed(
    question: str,
    answer: str,
    recorder: TraceRecorder,
    chart_map: dict[str, Any],
) -> str:
    """Attach one or more Plotly charts for visual requests, enrich multi-topic answers, and strip plotting code."""
    q_lower = question.lower()
    a_lower = answer.lower()
    asks_for_chart = any(kw in q_lower for kw in _CHART_INTENT_KEYWORDS)
    has_refusal = any(phrase in a_lower for phrase in _REFUSAL_PHRASES)
    has_plot_code = _contains_plotting_code(answer)
    has_code_or_refusal = has_refusal or has_plot_code

    if asks_for_chart or has_code_or_refusal:
        if not recorder.charts:
            for trace in reversed(recorder.sql_traces):
                if trace.get("ok") and trace.get("rows"):
                    df = pd.DataFrame(trace["rows"])
                    if len(df) >= 2:
                        num_cols = df.select_dtypes(include="number").columns.tolist()
                        label_cols = [c for c in df.columns if c not in num_cols]
                        try:
                            if num_cols and label_cols:
                                x_col, y_col = label_cols[0], num_cols[0]
                                ctype = _infer_chart_type(q_lower, x_col)
                                fig = build_chart(
                                    df,
                                    chart_type=ctype,
                                    x=x_col,
                                    y="" if ctype == "histogram" else y_col,
                                    title=f"{y_col} by {x_col}",
                                )
                                _append_unique_chart(recorder, fig)
                                break
                            if len(num_cols) >= 2 and not label_cols:
                                fig = build_chart(
                                    df,
                                    chart_type="scatter",
                                    x=num_cols[0],
                                    y=num_cols[1],
                                    title=f"{num_cols[1]} vs {num_cols[0]}",
                                )
                                _append_unique_chart(recorder, fig)
                                break
                            if len(num_cols) == 1 and not label_cols:
                                fig = build_chart(
                                    df,
                                    chart_type="histogram",
                                    x=num_cols[0],
                                    title=f"{num_cols[0]} Distribution",
                                )
                                _append_unique_chart(recorder, fig)
                                break
                        except Exception:  # noqa: BLE001
                            pass

        matched = _select_precomputed_charts(question, chart_map)
        if not recorder.charts or len(matched) >= 2:
            for fig in matched:
                _append_unique_chart(recorder, fig)

    if has_code_or_refusal:
        summary = _strip_plotting_code(answer)
        if recorder.charts and len(summary) < 15:
            return "Here is the interactive visualization generated from your loaded data (see chart below)."
        return summary or "Here is the interactive visualization generated from your loaded data (see chart below)."

    return answer


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def compile_bi_graph(
    llm: BaseChatModel,
    tools: list[Any],
    schema_text: str,
    doc_sources: list[str],
    precomputed_summary: str = "None",
    max_tool_rounds: int = 6,
) -> Any:
    """Compile a LangGraph StateGraph binding the LLM to BI tools."""
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)
    system_msg = SystemMessage(
        content=SYSTEM_PROMPT_TEMPLATE.format(
            schema_text=schema_text,
            doc_sources=", ".join(doc_sources) if doc_sources else "None",
            precomputed_summary=precomputed_summary or "None",
        )
    )

    def call_model(state: AgentState) -> dict[str, Any]:
        messages = [system_msg, *state["messages"]]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def finalize(state: AgentState) -> dict[str, Any]:
        history = list(state["messages"])
        if history and getattr(history[-1], "tool_calls", None):
            history = history[:-1]
        messages = [
            system_msg,
            *history,
            HumanMessage(
                content=(
                    "Tool call limit reached. Summarize only the verified findings from the "
                    "tool outputs above clearly and concisely."
                )
            ),
        ]
        response = llm.invoke(messages)
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        tool_rounds = sum(1 for m in state["messages"] if getattr(m, "type", "") == "tool")
        if getattr(last, "tool_calls", None):
            return "tools" if tool_rounds < max_tool_rounds else "finalize"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", tool_node)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "finalize": "finalize", END: END})
    graph.add_edge("tools", "agent")
    graph.add_edge("finalize", END)
    return graph.compile()


def run_bi_query(
    question: str,
    provider: str | None = None,
    model_name: str | None = None,
    db_path: str | Path | None = None,
    vector_store: LocalVectorStore | None = None,
    llm_override: BaseChatModel | None = None,
    chat_history: list[dict[str, Any]] | None = None,
    precomputed_dashboard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute an end-to-end BI question and return the answer, traces, charts, and latency."""
    start = time.perf_counter()
    recorder = TraceRecorder()
    profiles = profile_duckdb_tables(db_path=db_path)
    schema_text = format_schema_for_prompt(profiles)
    doc_sources = vector_store.list_sources() if vector_store else []

    if precomputed_dashboard is None:
        precomputed_dashboard = build_auto_dashboard(db_path=db_path)

    llm = llm_override or get_llm(provider=provider, model_name=model_name)
    tools = build_agent_tools(
        recorder=recorder,
        db_path=db_path,
        vector_store=vector_store,
        precomputed_charts=precomputed_dashboard.get("chart_map", {}),
    )
    app = compile_bi_graph(
        llm=llm,
        tools=tools,
        schema_text=schema_text,
        doc_sources=doc_sources,
        precomputed_summary=precomputed_dashboard.get("summary_text", "None"),
    )

    initial_messages: list[BaseMessage] = []
    if chat_history:
        for turn in chat_history[-4:]:
            q_text = str(turn.get("question", "")).strip()
            a_text = str(turn.get("answer", "")).strip()
            if q_text:
                initial_messages.append(HumanMessage(content=q_text))
            if a_text:
                initial_messages.append(AIMessage(content=a_text))
    initial_messages.append(HumanMessage(content=question))

    result_state = app.invoke({"messages": initial_messages})
    final_msg = result_state["messages"][-1]
    answer = getattr(final_msg, "content", str(final_msg))
    if isinstance(answer, list):
        answer = "\n".join(str(part.get("text", part)) if isinstance(part, dict) else str(part) for part in answer)
    # Strip closed markdown images, unclosed/truncated image tags, and any bare data:image base64 blobs
    answer = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", answer)
    answer = re.sub(r"!\[[^\]]*\]\([^\n]*", "", answer)
    answer = re.sub(r"data:image/[^\s)]+", "", answer)
    answer = _attach_fallback_chart_if_needed(
        question=question,
        answer=answer,
        recorder=recorder,
        chart_map=precomputed_dashboard.get("chart_map", {}),
    )
    # Unconditionally strip ALL remaining fenced code blocks (sql/json/python/plain) & raw tool JSON echoes
    answer = _strip_all_code_blocks(answer)
    if not answer and recorder.charts:
        answer = "Here is the interactive chart generated from your loaded data."

    latency_s = round(time.perf_counter() - start, 2)
    return {
        "answer": answer,
        "sql_traces": recorder.sql_traces,
        "rag_traces": recorder.rag_traces,
        "analytics_traces": recorder.analytics_traces,
        "charts": recorder.charts,
        "latency_s": latency_s,
    }
