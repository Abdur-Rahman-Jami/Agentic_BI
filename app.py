"""Streamlit web application for Agentic_BI."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

from src.agent.graph import run_bi_query
from src.agent.llm_factory import check_provider_status
from src.analytics.charts import build_chart
from src.analytics.dashboard import build_auto_dashboard
from src.config import settings
from src.ingestion.sample_bundle import create_sample_bundle
from src.ingestion.structured import (
    create_analytical_views,
    generate_first_look_brief,
    ingest_folder,
    ingest_tabular_file,
    profile_duckdb_tables,
)
from src.ingestion.unstructured import LocalVectorStore
from src.reporter import build_markdown_report, save_markdown_report

st.set_page_config(page_title="Agentic_BI — Local AI Analyst", page_icon="📊", layout="wide")


@st.cache_resource
def get_vector_store() -> LocalVectorStore:
    """Keep a single Qdrant local-disk client across Streamlit reruns."""
    return LocalVectorStore()


def _refresh_brief(vstore: LocalVectorStore) -> None:
    if settings.duckdb_path.exists():
        create_analytical_views()
    profiles = profile_duckdb_tables()
    docs = vstore.list_sources()
    st.session_state["brief"] = generate_first_look_brief(profiles, doc_sources=docs)
    st.session_state["dashboard"] = build_auto_dashboard()


def _handle_question(question: str, provider: str, model_name: str, vstore: LocalVectorStore) -> None:
    with st.spinner("Investigating across DuckDB, Qdrant, and Python tools..."):
        try:
            res = run_bi_query(
                question=question,
                provider=provider,
                model_name=model_name,
                vector_store=vstore,
                chat_history=st.session_state["history"][-4:],
                precomputed_dashboard=st.session_state.get("dashboard"),
            )
            st.session_state["history"].append({"question": question, **res})
        except Exception as exc:  # noqa: BLE001
            st.error(f"Agent error: {exc}")


def _render_chart_grid(charts: list[tuple[str, object]], key_prefix: str) -> None:
    for i in range(0, len(charts), 2):
        row_cols = st.columns(2)
        for j, (label, fig) in enumerate(charts[i : i + 2]):
            row_cols[j].plotly_chart(fig, width="stretch", key=f"{key_prefix}_{i}_{j}_{label}")


def _render_quick_chart_builder(table_names: list[str]) -> None:
    """Instant (<0.1s) interactive multi-chart builder without waiting on the LLM."""
    if not table_names or not settings.duckdb_path.exists():
        return

    with st.expander("⚡ Instant Chart Builder (All Chart Types — Zero LLM Wait)", expanded=False):
        chart_options = [
            "Bar",
            "Line",
            "Area",
            "Pie / Donut",
            "Scatter",
            "Histogram",
            "Box Plot",
            "Heatmap",
        ]
        c1, c2, c3, c4 = st.columns(4)
        selected_table = c1.selectbox("Table", options=table_names, key="qb_table")
        chart_label = c2.selectbox("Chart Type", options=chart_options, key="qb_type")

        with duckdb.connect(str(settings.duckdb_path), read_only=True) as conn:
            df = conn.execute(f'SELECT * FROM "{selected_table}" LIMIT 50000').df()

        if df.empty:
            st.info("Selected table is empty.")
            return

        raw_df = df.sample(n=4000, random_state=42) if len(df) > 4000 else df
        all_cols = df.columns.tolist()
        num_cols = df.select_dtypes(include="number").columns.tolist() or all_cols
        type_map = {
            "Bar": "bar",
            "Line": "line",
            "Area": "area",
            "Pie / Donut": "donut",
            "Scatter": "scatter",
            "Histogram": "histogram",
            "Box Plot": "box",
            "Heatmap": "heatmap",
        }
        ctype = type_map[chart_label]

        try:
            if ctype == "histogram":
                x_col = c3.selectbox("Numeric Column", options=num_cols, key="qb_x_hist")
                color_col = c4.selectbox("Color (Optional)", options=["None"] + all_cols, key="qb_col_hist")
                fig = build_chart(
                    raw_df,
                    chart_type="histogram",
                    x=x_col,
                    title=f"Distribution of {x_col}",
                    color=None if color_col == "None" else color_col,
                )
            elif ctype == "heatmap":
                x_col = c3.selectbox("X-Axis", options=all_cols, key="qb_x_hm")
                y_col = c4.selectbox("Y-Axis", options=all_cols, index=min(1, len(all_cols) - 1), key="qb_y_hm")
                z_col = st.selectbox("Value (Color Intensity)", options=num_cols, key="qb_z_hm")
                if x_col == y_col:
                    st.info("Select two different columns for X-Axis and Y-Axis to build a Heatmap.")
                    return
                fig = build_chart(raw_df, chart_type="heatmap", x=x_col, y=y_col, z=z_col, title=f"{z_col} ({y_col} × {x_col})")
            else:
                x_col = c3.selectbox("Group / X-Axis", options=all_cols, key="qb_x")
                y_col = c4.selectbox("Metric / Y-Axis", options=num_cols, key="qb_y")
                if ctype in {"bar", "line", "area", "donut"} and x_col != y_col and pd.api.types.is_numeric_dtype(df[y_col]):
                    plot_df = df.groupby(x_col, as_index=False)[y_col].sum().sort_values(y_col, ascending=False).head(25)
                else:
                    plot_df = raw_df
                fig = build_chart(plot_df, chart_type=ctype, x=x_col, y=y_col, title=f"{y_col} by {x_col}")

            st.plotly_chart(fig, width="stretch", key="qb_plot")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not render chart with these columns: {exc}")


def main() -> None:
    vstore = get_vector_store()
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "brief" not in st.session_state or "dashboard" not in st.session_state:
        _refresh_brief(vstore)

    st.title("📊 Agentic_BI — Local-First AI Business Analyst")
    st.caption("Instant Executive Dashboard + Hybrid SQL (DuckDB) & Financial PDF RAG (Docling & Qdrant)")

    # === Sidebar ===
    with st.sidebar:
        st.header("⚙️ Model Provider")
        provider_choice = st.selectbox(
            "Select LLM",
            options=["ollama", "gemini"],
            index=0 if settings.llm_provider == "ollama" else 1,
            format_func=lambda p: f"Local: Ollama ({settings.ollama_model})"
            if p == "ollama"
            else f"Cloud: Gemini ({settings.gemini_model})",
        )
        model_override = st.text_input(
            "Model Name",
            value=settings.ollama_model if provider_choice == "ollama" else settings.gemini_model,
        )
        status = check_provider_status(provider_choice)
        if status["ready"]:
            st.success(status["detail"])
        else:
            st.warning(status["detail"])

        st.divider()
        st.header("📁 Data & Documents")
        uploaded = st.file_uploader(
            "Upload CSV, Excel (.xlsx), or PDF",
            type=["csv", "xlsx", "xls", "pdf"],
            accept_multiple_files=True,
        )
        if uploaded and st.button("Ingest Uploaded Files", width="stretch"):
            with st.spinner("Ingesting files..."):
                for up in uploaded:
                    dest = Path(settings.uploads_dir) / up.name
                    dest.write_bytes(up.getvalue())
                    if dest.suffix.lower() == ".pdf":
                        vstore.index_pdf(dest)
                    else:
                        ingest_tabular_file(dest)
                create_analytical_views()
                st.session_state.pop("dash_table_select", None)
                _refresh_brief(vstore)
            st.success(f"Ingested {len(uploaded)} file(s).")
            st.rerun()

        if st.button("🚀 Load Sample Business Bundle", width="stretch"):
            with st.spinner("Loading sample sales.csv, customers.xlsx, and quarterly_report.pdf..."):
                bundle = create_sample_bundle()
                ingest_tabular_file(bundle["sales_csv"])
                ingest_tabular_file(bundle["customers_xlsx"])
                vstore.index_pdf(bundle["quarterly_report_pdf"])
                st.session_state.pop("dash_table_select", None)
                _refresh_brief(vstore)
            st.success("Sample bundle loaded!")

        subfolders = sorted(
            d for d in settings.uploads_dir.iterdir()
            if d.is_dir() and any(f.suffix.lower() in {".csv", ".xlsx", ".xls"} for f in d.iterdir() if f.is_file())
        )
        if subfolders:
            st.subheader("📂 Local Dataset Folders")
            selected_folder = st.selectbox("Select Folder", options=[d.name for d in subfolders], key="local_folder_select")
            skip_geo = st.checkbox("Skip 58MB geolocation CSV (faster)", value=True, key="skip_geo_cb")
            if st.button("📂 Clear & Load Selected Folder", width="stretch"):
                with st.spinner(f"Ingesting `{selected_folder}` into DuckDB..."):
                    if settings.duckdb_path.exists():
                        settings.duckdb_path.unlink()
                    vstore.clear()
                    st.session_state["history"] = []
                    st.session_state.pop("dash_table_select", None)
                    info = ingest_folder(settings.uploads_dir / selected_folder, skip_geolocation=skip_geo)
                    _refresh_brief(vstore)
                view_note = f" + view(s): {', '.join(info['views'])}" if info["views"] else ""
                st.success(f"Loaded {len(info['tables'])} table(s){view_note}!")
                st.rerun()

        if st.button("🗑️ Clear Loaded Data & Chat", width="stretch"):
            if settings.duckdb_path.exists():
                settings.duckdb_path.unlink()
            vstore.clear()
            st.session_state["history"] = []
            st.session_state.pop("dash_table_select", None)
            _refresh_brief(vstore)
            st.rerun()

        st.divider()
        if st.session_state["history"]:
            report_md = build_markdown_report(
                st.session_state["history"],
                brief=st.session_state.get("brief"),
                provider_label=f"{provider_choice} ({model_override})",
            )
            st.download_button(
                "📄 Export Executive Report (.md)",
                data=report_md,
                file_name="agentic_bi_report.md",
                mime="text/markdown",
                width="stretch",
                on_click=lambda: save_markdown_report(report_md),
            )

    brief = st.session_state.get("brief", {})
    dash = st.session_state.get("dashboard", {"kpis": [], "charts": []})

    tab_dash, tab_chat = st.tabs(["📊 Executive Dashboard", "💬 AI Analyst Chat"])

    # === Tab 1: Instant Executive Dashboard (<1s, Zero LLM Wait) ===
    with tab_dash:
        table_names = brief.get("table_names", [])
        selected_dash_table: str | None = None
        if len(table_names) >= 2:
            preferred = (
                "sla_sales_retention_view",
                "sales",
                "olist_order_items_dataset",
                "olist_order_payments_dataset",
            )
            default_idx = next((table_names.index(name) for name in preferred if name in table_names), 0)
            selected_dash_table = st.selectbox(
                "Dashboard Table",
                options=table_names,
                index=default_idx,
                key="dash_table_select",
            )
            dash = build_auto_dashboard(primary_table=selected_dash_table)

        filter_options = dash.get("filter_options", {})
        active_filters: dict[str, str] = {}
        if filter_options:
            slicer_items = list(filter_options.items())[:3]
            slicer_cols = st.columns(len(slicer_items))
            for col, (fkey, vals) in zip(slicer_cols, slicer_items):
                label = fkey.replace("_", " ").title()
                sel = col.selectbox(
                    label,
                    options=["All"] + vals,
                    key=f"slicer_{selected_dash_table or 'default'}_{fkey}",
                )
                if sel != "All":
                    active_filters[fkey] = sel
            if active_filters:
                dash = build_auto_dashboard(primary_table=selected_dash_table, filters=active_filters)

        if not dash["kpis"] and not dash["charts"]:
            if active_filters:
                st.warning("No records match the selected filters. Try resetting one or more slicers to **All**.")
            else:
                st.info("No data loaded yet. Click **🚀 Load Sample Business Bundle** or upload files in the sidebar.")
        else:
            st.caption(f"🏷️ **Detected Domain:** {dash.get('domain', 'General Business Analytics')}")
            kpis = dash["kpis"]
            for i in range(0, len(kpis), 4):
                kpi_cols = st.columns(min(4, len(kpis) - i))
                for col, item in zip(kpi_cols, kpis[i : i + 4]):
                    col.metric(item["label"], item["value"])

            st.divider()
            charts = dash["charts"]

            def _bucket(name: str) -> str:
                nl = name.lower()
                if any(k in nl for k in ("trend", "forecast", "margin", "rate")):
                    return "trend"
                if any(k in nl for k in ("breakdown", "share", "donut", "heatmap", "pareto", " by ")):
                    return "share"
                return "other"

            trend_charts = [(n, f) for n, f in charts if _bucket(n) == "trend"]
            share_charts = [(n, f) for n, f in charts if _bucket(n) == "share"]
            other_charts = [(n, f) for n, f in charts if _bucket(n) == "other"]

            if trend_charts:
                st.subheader("📈 Trends, Rates & Forecast")
                _render_chart_grid(trend_charts, "dash_trend")
            if share_charts:
                st.subheader("🥧 Share, Breakdown & Pareto")
                _render_chart_grid(share_charts, "dash_share")
            if other_charts:
                st.subheader("🔬 Distribution, Outliers & Correlation")
                _render_chart_grid(other_charts, "dash_other")

            _render_quick_chart_builder(brief.get("table_names", []))

    # === Tab 2: Conversational AI Analyst ===
    with tab_chat:
        with st.expander("🔍 First Look Data Brief", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Structured Tables", brief.get("tables_loaded", 0))
            c2.metric("Total Rows", brief.get("total_rows", 0))
            c3.metric("Indexed PDFs", len(brief.get("doc_sources", [])))

            if brief.get("table_names"):
                st.write("**Tables:**", ", ".join(f"`{t}`" for t in brief["table_names"]))
            if brief.get("doc_sources"):
                st.write("**Documents:**", ", ".join(f"`{d}`" for d in brief["doc_sources"]))

            st.write("**Starter Questions:**")
            cols = st.columns(min(len(brief.get("starter_questions", [])) or 1, 2))
            for idx, sq in enumerate(brief.get("starter_questions", [])):
                if cols[idx % len(cols)].button(sq, key=f"starter_{idx}"):
                    _handle_question(sq, provider_choice, model_override, vstore)
                    st.rerun()

        for idx, turn in enumerate(st.session_state["history"]):
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                st.write(turn["answer"])
                turn_charts = turn.get("charts", [])
                if len(turn_charts) == 1:
                    st.plotly_chart(turn_charts[0], width="stretch", key=f"chart_{idx}_0")
                elif len(turn_charts) >= 2:
                    _render_chart_grid([(f"c{c_idx}", fig) for c_idx, fig in enumerate(turn_charts)], f"chart_{idx}")

                with st.expander(f"🔎 How I got this (Latency: {turn.get('latency_s', 0)}s)"):
                    if turn.get("sql_traces"):
                        st.subheader("SQL Queries")
                        for st_item in turn["sql_traces"]:
                            st.code(st_item.get("sql", ""), language="sql")
                            if not st_item.get("ok"):
                                st.error(st_item.get("error", ""))
                    if turn.get("rag_traces"):
                        st.subheader("Retrieved Document Chunks")
                        for rt in turn["rag_traces"]:
                            for hit in rt.get("hits", []):
                                st.markdown(f"- **{hit['source']}** (score `{hit['score']}`): {hit['text'][:300]}...")
                    if turn.get("analytics_traces"):
                        st.subheader("Python Analytics Outputs")
                        st.json(turn["analytics_traces"])

        prompt = st.chat_input("Ask a business or financial question...")
        if prompt:
            _handle_question(prompt, provider_choice, model_override, vstore)
            st.rerun()


if __name__ == "__main__":
    main()
