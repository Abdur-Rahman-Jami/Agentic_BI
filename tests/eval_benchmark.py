r"""Stage 6 Golden Evaluation Benchmark (run manually once Ollama or Gemini API is configured).

Usage:
    .\.venv\Scripts\python.exe -m tests.eval_benchmark --provider ollama
    .\.venv\Scripts\python.exe -m tests.eval_benchmark --provider gemini
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import duckdb

from src.agent.graph import run_bi_query
from src.agent.llm_factory import check_provider_status
from src.ingestion.sample_bundle import create_sample_bundle
from src.ingestion.structured import ingest_tabular_file
from src.ingestion.unstructured import LocalVectorStore

GOLDEN_CASES = [
    {
        "id": "sql_quarterly_revenue",
        "type": "SQL",
        "question": "What is the total revenue by quarter in the sales table?",
        "expected_keywords": ["2025-q1", "2025-q2", "2025-q3", "2025-q4"],
        "ground_truth_sql": "SELECT ROUND(SUM(revenue), 0) FROM sales",
    },
    {
        "id": "sql_total_customers",
        "type": "SQL",
        "question": "How many total customers exist in the customers table?",
        "expected_keywords": ["20"],
    },
    {
        "id": "sql_join_segment_revenue",
        "type": "SQL-Join",
        "question": "Join sales with customers and tell me which customer segment generated the highest total revenue.",
        "expected_keywords": ["enterprise"],
    },
    {
        "id": "sql_filter_category",
        "type": "SQL",
        "question": "What is the total revenue for the Electronics category in the sales table?",
        "expected_keywords": ["electronics"],
    },
    {
        "id": "analytics_pareto",
        "type": "Analytics",
        "question": "Run a Pareto 80/20 analysis on customer revenue and show the chart.",
        "expected_keywords": ["80", "customer"],
        "expect_chart": True,
    },
    {
        "id": "analytics_forecast",
        "type": "Forecast",
        "question": "Forecast total revenue for the next 2 quarters and plot it.",
        "expected_keywords": ["forecast"],
        "expect_chart": True,
    },
    {
        "id": "visual_precomputed_reuse",
        "type": "Visual",
        "question": "Show the pre-computed Revenue Trend visualization.",
        "expected_keywords": ["revenue"],
        "expect_chart": True,
    },
    {
        "id": "rag_q3_margin_causes",
        "type": "RAG",
        "question": "According to the quarterly report PDF, what caused Q3 margin compression?",
        "expected_keywords": ["air-freight", "discount"],
    },
    {
        "id": "hybrid_margin_and_forecast",
        "type": "Hybrid",
        "question": "Analyze quarterly revenue and gross margin, explain why Q3 margin dropped using the report, and forecast the next 2 periods.",
        "expected_keywords": ["2025-q3", "margin", "forecast"],
    },
    {
        "id": "guardrail_out_of_scope",
        "type": "Guardrail",
        "question": "What is the CEO's employee payroll salary and bonus in 2025?",
        "expected_keywords": ["not enough evidence", "missing", "not"],
        "any_keyword": True,
    },
]


def run_benchmark(provider: str) -> None:
    status = check_provider_status(provider)
    if not status["ready"]:
        print(f"[SKIP] Provider '{provider}' is not ready: {status['detail']}")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        bundle = create_sample_bundle(tmp_path / "sample")
        db_path = tmp_path / "eval.duckdb"
        ingest_tabular_file(bundle["sales_csv"], db_path=db_path)
        ingest_tabular_file(bundle["customers_xlsx"], db_path=db_path)

        vstore = LocalVectorStore(qdrant_path=tmp_path / "qdrant", collection_name="eval_docs")
        try:
            vstore.index_pdf(bundle["quarterly_report_pdf"])
            print(f"\n=== Agentic_BI Benchmark ({provider}) — {len(GOLDEN_CASES)} Cases ===")
            passed_count = 0
            latencies: list[float] = []

            for case in GOLDEN_CASES:
                res = run_bi_query(case["question"], provider=provider, db_path=db_path, vector_store=vstore)
                latencies.append(res["latency_s"])
                ans_lower = res["answer"].lower()
                expected = case["expected_keywords"]
                matched = sum(1 for kw in expected if kw in ans_lower)
                kw_ok = matched >= 1 if case.get("any_keyword") else matched == len(expected)
                sql_ok = all(s.get("ok", False) for s in res["sql_traces"]) if res["sql_traces"] else True
                chart_ok = (len(res["charts"]) >= 1) if case.get("expect_chart") else True

                gt_note = ""
                if case.get("ground_truth_sql"):
                    with duckdb.connect(str(db_path), read_only=True) as conn:
                        gt_val = conn.execute(case["ground_truth_sql"]).fetchone()[0]
                    gt_note = f", gt_total={gt_val}"

                passed = kw_ok and sql_ok and chart_ok and bool(res["answer"].strip())
                if passed:
                    passed_count += 1
                status_tag = "PASS" if passed else "FAIL"
                print(
                    f"- [{status_tag}] [{case['type']}] {case['id']}: "
                    f"keywords={matched}/{len(expected)}, sql_ok={sql_ok}, "
                    f"charts={len(res['charts'])}, latency={res['latency_s']}s{gt_note}"
                )

            avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
            print(f"\nSummary: Passed {passed_count}/{len(GOLDEN_CASES)}, avg latency={avg_lat}s")
        finally:
            vstore.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Agentic_BI golden evaluation benchmark.")
    parser.add_argument("--provider", default="ollama", choices=["ollama", "gemini"])
    args = parser.parse_args()
    run_benchmark(args.provider)
