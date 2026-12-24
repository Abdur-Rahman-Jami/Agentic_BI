"""Stage 4 & 5 offline tests: tools, mocked LangGraph execution, provider checks, and report export."""

from pathlib import Path
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.agent.graph import compile_bi_graph, run_bi_query
from src.agent.llm_factory import check_provider_status, get_llm
from src.agent.tools import TraceRecorder, build_agent_tools
from src.analytics.dashboard import build_auto_dashboard
from src.ingestion.sample_bundle import create_sample_bundle
from src.ingestion.structured import ingest_tabular_file
from src.reporter import build_markdown_report, save_markdown_report


class _ToolBindingFakeChat(GenericFakeChatModel):
    """Minimal fake chat model supporting bind_tools() for offline LangGraph testing."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self


def test_tools_and_mocked_langgraph_agent(tmp_path: Path):
    """Verify BI tools, error recovery, precomputed visuals, finalize fallback, and history forwarding."""
    bundle = create_sample_bundle(tmp_path / "sample")
    db_path = tmp_path / "agent.duckdb"
    ingest_tabular_file(bundle["sales_csv"], db_path=db_path)
    dash = build_auto_dashboard(db_path=db_path)

    # Direct tool test + column error recovery + precomputed visual attachment
    recorder = TraceRecorder()
    tools = build_agent_tools(
        recorder=recorder,
        db_path=db_path,
        vector_store=None,
        precomputed_charts=dash["chart_map"],
    )
    tool_map = {t.name: t for t in tools}

    out = tool_map["query_sql"].invoke({"sql": "SELECT COUNT(*) AS cnt FROM sales"})
    assert '"cnt": 120' in out
    assert len(recorder.sql_traces) == 1

    bad_chart_out = tool_map["create_chart"].invoke(
        {
            "sql": "SELECT quarter, SUM(revenue) AS rev FROM sales GROUP BY quarter",
            "chart_type": "bar",
            "x_col": "quarter",
            "y_col": "wrong_col",
            "title": "Bad Chart",
        }
    )
    assert '"ok": false' in bad_chart_out
    assert "available_columns" in bad_chart_out

    pre_out = tool_map["get_precomputed_visual"].invoke({"visual_name": "Revenue Forecast"})
    assert '"ok": true' in pre_out
    assert len(recorder.charts) == 1

    # Mocked LangGraph multi-step tool call + chat_history forwarding
    captured_inputs: list[Any] = []

    class _RecordingFakeChat(_ToolBindingFakeChat):
        def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
            captured_inputs.append(input)
            return super().invoke(input, config=config, **kwargs)

    fake_llm = _RecordingFakeChat(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "query_sql", "args": {"sql": "SELECT COUNT(*) AS cnt FROM sales"}, "id": "call_1"}],
                ),
                AIMessage(content="There are 120 rows in the sales table."),
            ]
        )
    )
    res = run_bi_query(
        question="And how many rows now?",
        db_path=db_path,
        vector_store=None,
        llm_override=fake_llm,
        chat_history=[{"question": "Earlier question", "answer": "Earlier answer"}],
        precomputed_dashboard=dash,
    )
    assert "120" in res["answer"]
    assert len(res["sql_traces"]) == 1
    assert res["sql_traces"][0]["ok"] is True
    assert any("Earlier question" in str(m.content) for m in captured_inputs[0])

    # Max tool rounds -> finalize fallback node returns non-empty summary
    limit_llm = _ToolBindingFakeChat(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "query_sql", "args": {"sql": "SELECT COUNT(*) AS cnt FROM sales"}, "id": "c1"}],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "query_sql", "args": {"sql": "SELECT COUNT(*) AS cnt FROM sales"}, "id": "c2"}],
                ),
                AIMessage(content="Summary after tool limit: 120 rows found."),
            ]
        )
    )
    limit_graph = compile_bi_graph(
        llm=limit_llm,
        tools=tools,
        schema_text="sales",
        doc_sources=[],
        max_tool_rounds=1,
    )
    limit_res = limit_graph.invoke({"messages": [{"role": "user", "content": "Count rows"}]})
    assert "120 rows found" in limit_res["messages"][-1].content


def test_provider_validation_and_report_export(tmp_path: Path):
    """Verify provider status checks and Markdown report generation/saving."""
    status = check_provider_status("unknown_provider")
    assert status["ready"] is False

    try:
        get_llm(provider="unknown_provider")
        assert False, "Expected ValueError for unknown provider"
    except ValueError:
        pass

    md = build_markdown_report(
        conversation=[
            {
                "question": "Why did Q3 margin drop?",
                "answer": "Air-freight costs and 18% promotional discounts.",
                "sql_traces": [{"sql": "SELECT quarter, SUM(revenue) FROM sales GROUP BY quarter"}],
                "rag_traces": [{"hits": [{"source": "quarterly_report.pdf", "score": 0.91}]}],
            }
        ],
        brief={"table_names": ["sales"], "total_rows": 120, "doc_sources": ["quarterly_report.pdf"]},
    )
    assert "Executive Analysis Report" in md
    assert "quarterly_report.pdf" in md
    saved = save_markdown_report(md, reports_dir=tmp_path / "reports", filename="test_report.md")
    assert saved.exists()


def test_chart_refusal_fallback_attaches_plotly_chart(tmp_path: Path):
    """If the LLM claims a text-based environment and omits a tool call, attach a Plotly chart and clean the reply."""
    bundle = create_sample_bundle(tmp_path / "sample")
    db_path = tmp_path / "refusal.duckdb"
    ingest_tabular_file(bundle["sales_csv"], db_path=db_path)

    refusal_llm = _ToolBindingFakeChat(
        messages=iter(
            [
                AIMessage(
                    content=(
                        "I apologize for the confusion. Since we are in a text-based environment, "
                        "the charts cannot be displayed directly here.\n"
                        "```python\nimport matplotlib.pyplot as plt\nplt.plot([1, 2], [3, 4])\n```"
                    )
                )
            ]
        )
    )
    res = run_bi_query(
        question="generate the revenue chart",
        db_path=db_path,
        vector_store=None,
        llm_override=refusal_llm,
    )
    assert len(res["charts"]) == 1
    assert "text-based environment" not in res["answer"].lower()
    assert "matplotlib" not in res["answer"].lower()

    # Requesting a pie chart of revenue share should attach the pre-computed Donut chart
    pie_llm = _ToolBindingFakeChat(
        messages=iter(
            [
                AIMessage(
                    content="I cannot display charts in this text-based environment."
                )
            ]
        )
    )
    pie_res = run_bi_query(
        question="show me a pie chart of revenue share by category",
        db_path=db_path,
        vector_store=None,
        llm_override=pie_llm,
    )
    assert len(pie_res["charts"]) == 1
    assert pie_res["charts"][0].data[0].type == "pie"


def test_multi_chart_tool_and_broad_question_attachment(tmp_path: Path):
    """get_precomputed_visual supports comma-separated/'all', and broad questions attach multiple charts."""
    bundle = create_sample_bundle(tmp_path / "sample")
    db_path = tmp_path / "multi.duckdb"
    ingest_tabular_file(bundle["sales_csv"], db_path=db_path)
    dash = build_auto_dashboard(db_path=db_path)

    # 1. Comma-separated precomputed tool call
    rec_csv = TraceRecorder()
    tools_csv = build_agent_tools(recorder=rec_csv, db_path=db_path, precomputed_charts=dash["chart_map"])
    tmap = {t.name: t for t in tools_csv}
    out_csv = tmap["get_precomputed_visual"].invoke({"visual_name": "Revenue Trend, Margin by Period"})
    assert '"ok": true' in out_csv
    assert len(rec_csv.charts) == 2

    # 2. "all" precomputed tool call (deduplicated)
    out_all = tmap["get_precomputed_visual"].invoke({"visual_name": "all"})
    assert '"ok": true' in out_all
    assert len(rec_csv.charts) == len(dash["chart_map"])

    # 3. Broad question ("lower revenue and cost out of all") attaches all pre-computed charts even if LLM returns 0
    broad_llm = _ToolBindingFakeChat(
        messages=iter([AIMessage(content="Electronics had lower margins in Q3 due to high costs.")])
    )
    broad_res = run_bi_query(
        question="give me chart record with explanation for the lower revenue and cost out of all",
        db_path=db_path,
        vector_store=None,
        llm_override=broad_llm,
        precomputed_dashboard=dash,
    )
    assert len(broad_res["charts"]) >= 5
    titles = [getattr(getattr(f.layout, "title", None), "text", "") for f in broad_res["charts"]]
    assert len(titles) == len(set(titles))


def test_unclosed_base64_image_stripped(tmp_path: Path):
    """Truncated markdown base64 image tags with no closing ')' must be completely removed."""
    bundle = create_sample_bundle(tmp_path / "sample")
    db_path = tmp_path / "b64.duckdb"
    ingest_tabular_file(bundle["sales_csv"], db_path=db_path)

    truncated_llm = _ToolBindingFakeChat(
        messages=iter(
            [
                AIMessage(
                    content=(
                        "Lowest revenue records are from Cloud Software.\n\n"
                        "![Lowest Revenue Records](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAo"
                    )
                )
            ]
        )
    )
    res = run_bi_query(
        question="show lowest revenue",
        db_path=db_path,
        vector_store=None,
        llm_override=truncated_llm,
    )
    assert "data:image" not in res["answer"]
    assert "iVBORw0KGgo" not in res["answer"]
    assert "Lowest revenue records" in res["answer"]


def test_python_code_without_refusal_stripped_on_custom_dataset(tmp_path: Path):
    """Any uploaded custom CSV gets matching Plotly chart(s) and Python plotting code is always stripped."""
    import pandas as pd

    csv_path = tmp_path / "hr_salaries.csv"
    pd.DataFrame(
        {
            "department": ["Eng", "Eng", "Sales", "Sales", "HR"],
            "salary": [120000, 135000, 90000, 95000, 80000],
            "years_exp": [5, 7, 3, 4, 2],
        }
    ).to_csv(csv_path, index=False)
    db_path = tmp_path / "hr.duckdb"
    ingest_tabular_file(csv_path, db_path=db_path)

    code_llm = _ToolBindingFakeChat(
        messages=iter(
            [
                AIMessage(
                    content=(
                        "Here is the Python code to generate the salary distribution chart:\n"
                        "```python\nimport matplotlib.pyplot as plt\nplt.hist(df['salary'])\n```"
                    )
                )
            ]
        )
    )
    res = run_bi_query(
        question="show me a histogram of salary distribution",
        db_path=db_path,
        vector_store=None,
        llm_override=code_llm,
    )
    assert len(res["charts"]) >= 1
    assert "matplotlib" not in res["answer"].lower()
    assert "```python" not in res["answer"].lower()
    assert res["answer"].strip() != ""


def test_echoed_tool_json_stripped_from_answer(tmp_path: Path):
    """Echoed raw create_chart JSON payloads (closed or truncated) are stripped while prose is preserved."""
    bundle = create_sample_bundle(tmp_path / "sample")
    db_path = tmp_path / "echo.duckdb"
    ingest_tabular_file(bundle["sales_csv"], db_path=db_path)

    echo_llm = _ToolBindingFakeChat(
        messages=iter(
            [
                AIMessage(
                    content=(
                        "### Drivers & Evidence\nSteady growth across regions.\n\n"
                        "### Recommendations\n1. Expand marketing.\n\n"
                        "Here is the line chart:\n"
                        "```json\n{\n  \"chart_type\": \"line\",\n  \"chart_created\": \"Monthly Revenue\",\n"
                        "  \"rows_plotted\": 23,\n  \"data\": [\n    {\"order_month\": \"2016-09\", \"total_revenue\": 134.97}"
                    )
                )
            ]
        )
    )
    res = run_bi_query(
        question="show monthly revenue chart",
        db_path=db_path,
        vector_store=None,
        llm_override=echo_llm,
    )
    assert "chart_type" not in res["answer"]
    assert "chart_created" not in res["answer"]
    assert "rows_plotted" not in res["answer"]
    assert "Drivers & Evidence" in res["answer"]
    assert "Recommendations" in res["answer"]


def test_all_fenced_code_blocks_stripped(tmp_path: Path):
    """All fenced code blocks (sql/json/python/plain, closed or unclosed) are stripped while tables survive."""
    bundle = create_sample_bundle(tmp_path / "sample")
    db_path = tmp_path / "nocode.duckdb"
    ingest_tabular_file(bundle["sales_csv"], db_path=db_path)

    llm = _ToolBindingFakeChat(
        messages=iter(
            [
                AIMessage(
                    content=(
                        "### Key Metrics\n"
                        "| Segment | Revenue |\n"
                        "| :--- | :--- |\n"
                        "| Enterprise | $500,000 |\n\n"
                        "```sql\nSELECT * FROM sales;\n```\n\n"
                        "```json\n{\"foo\": \"bar\"}\n```\n\n"
                        "```\nplain code block\n```\n\n"
                        "Here is the code you can run:\n"
                        "```python\nimport plotly.express as px\nfig = px.bar(df)"
                    )
                )
            ]
        )
    )
    res = run_bi_query(
        question="show segment revenue summary",
        db_path=db_path,
        vector_store=None,
        llm_override=llm,
    )
    assert "```" not in res["answer"]
    assert "SELECT * FROM sales" not in res["answer"]
    assert "plain code block" not in res["answer"]
    assert "plotly.express" not in res["answer"]
    assert "| Segment | Revenue |" in res["answer"]
    assert "| Enterprise | $500,000 |" in res["answer"]
