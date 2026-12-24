"""Stage 2 tests: structured ingestion (DuckDB), profiling, and unstructured RAG (Docling + Qdrant)."""

from pathlib import Path

from src.ingestion.sample_bundle import create_sample_bundle
from src.ingestion.structured import (
    format_schema_for_prompt,
    generate_first_look_brief,
    ingest_tabular_file,
    profile_duckdb_tables,
)
from src.ingestion.unstructured import LocalVectorStore


def test_sample_bundle_and_duckdb_ingestion(tmp_path: Path):
    """Sample CSV and Excel ingest into DuckDB and produce valid profiles + First Look brief."""
    bundle = create_sample_bundle(tmp_path / "sample")
    db_path = tmp_path / "test.duckdb"

    res_sales = ingest_tabular_file(bundle["sales_csv"], db_path=db_path)
    res_cust = ingest_tabular_file(bundle["customers_xlsx"], db_path=db_path)

    assert res_sales[0]["table_name"] == "sales"
    assert res_sales[0]["rows"] == 120
    assert res_cust[0]["table_name"] == "customers"
    assert res_cust[0]["rows"] == 20

    profiles = profile_duckdb_tables(db_path=db_path)
    assert len(profiles) == 2

    schema_text = format_schema_for_prompt(profiles)
    assert "Table `sales` (120 rows)" in schema_text
    assert "Table `customers` (20 rows)" in schema_text

    brief = generate_first_look_brief(profiles, doc_sources=["quarterly_report.pdf"])
    assert brief["tables_loaded"] == 2
    assert brief["total_rows"] == 140
    assert len(brief["starter_questions"]) >= 3


def test_latin1_csv_fallback_ingestion(tmp_path: Path):
    """Non-UTF-8 (latin-1) external CSVs with special characters ingest cleanly via fallback."""
    csv_path = tmp_path / "eu_sales.csv"
    csv_path.write_bytes("city,revenue\nCafé Paris,£1200\nMünchen,£950\n".encode("latin-1"))
    db_path = tmp_path / "latin1.duckdb"

    res = ingest_tabular_file(csv_path, db_path=db_path)
    assert res[0]["table_name"] == "eu_sales"
    assert res[0]["rows"] == 2


def test_pdf_docling_and_qdrant_search(tmp_path: Path):
    """Sample PDF parses with Docling, embeds on CPU, indexes into Qdrant, and retrieves relevant text."""
    bundle = create_sample_bundle(tmp_path / "sample")
    store = LocalVectorStore(qdrant_path=tmp_path / "qdrant_db", collection_name="test_docs")
    try:
        info = store.index_pdf(bundle["quarterly_report_pdf"])
        assert info["source"] == "quarterly_report.pdf"
        assert info["chunks_indexed"] >= 1

        hits = store.search("Why did gross margin drop in Q3?", top_k=3)
        assert len(hits) >= 1
        combined_text = " ".join(h["text"].lower() for h in hits)
        assert "air-freight" in combined_text or "promotional" in combined_text or "margin" in combined_text
        assert "quarterly_report.pdf" in store.list_sources()

        # Re-indexing a shorter PDF with the same filename must remove stale trailing chunks
        from src.ingestion.sample_bundle import _write_minimal_text_pdf

        short_pdf = tmp_path / "sample" / "quarterly_report.pdf"
        _write_minimal_text_pdf(short_pdf, ["Brief updated memo: only sea freight used in 2026."])
        re_info = store.index_pdf(short_pdf)
        assert re_info["chunks_indexed"] == 1
        points, _ = store.client.scroll(collection_name="test_docs", limit=50, with_payload=True)
        assert len(points) == 1
        assert "sea freight" in points[0].payload["text"].lower()
    finally:
        store.close()
