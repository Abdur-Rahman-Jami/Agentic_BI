"""Structured data ingestion (CSV/Excel -> DuckDB) and automatic schema/KPI profiling."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.config import settings


def _sanitize_identifier(name: str) -> str:
    """Convert arbitrary file/sheet/column names into safe lowercase SQL identifiers."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip().lower()).strip("_")
    if not cleaned:
        cleaned = "col"
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


def _clean_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize DataFrame column names to unique, safe SQL identifiers."""
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for col in df.columns:
        base = _sanitize_identifier(str(col))
        count = seen.get(base, 0)
        seen[base] = count + 1
        new_cols.append(base if count == 0 else f"{base}_{count}")
    out = df.copy()
    out.columns = new_cols
    return out


def ingest_tabular_file(
    file_path: str | Path,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Ingest a CSV or Excel (.xlsx/.xls) file into DuckDB.

    Returns a list of dicts describing each created/replaced table.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Tabular file not found: {path}")

    target_db = Path(db_path) if db_path else settings.duckdb_path
    target_db.parent.mkdir(parents=True, exist_ok=True)

    suffix = path.suffix.lower()
    stem = _sanitize_identifier(path.stem)
    ingested: list[dict[str, Any]] = []

    if suffix == ".csv":
        try:
            with duckdb.connect(str(target_db)) as conn:
                conn.execute(
                    "CREATE OR REPLACE TEMP TABLE _tmp_csv AS SELECT * FROM read_csv_auto(?, header=true)",
                    [str(path)],
                )
                desc_rows = conn.execute("DESCRIBE _tmp_csv").fetchall()
                seen: dict[str, int] = {}
                select_parts: list[str] = []
                clean_cols: list[str] = []
                for row in desc_rows:
                    orig = str(row[0])
                    base = _sanitize_identifier(orig)
                    count = seen.get(base, 0)
                    seen[base] = count + 1
                    clean = base if count == 0 else f"{base}_{count}"
                    clean_cols.append(clean)
                    orig_escaped = orig.replace('"', '""')
                    select_parts.append(f'"{orig_escaped}" AS "{clean}"')

                select_sql = ", ".join(select_parts)
                conn.execute(f'CREATE OR REPLACE TABLE "{stem}" AS SELECT {select_sql} FROM _tmp_csv')
                row_count = int(conn.execute(f'SELECT COUNT(*) FROM "{stem}"').fetchone()[0])
                conn.execute("DROP TABLE IF EXISTS _tmp_csv")
                ingested.append(
                    {
                        "table_name": stem,
                        "rows": row_count,
                        "columns": clean_cols,
                        "source_file": path.name,
                    }
                )
            return ingested
        except Exception:  # noqa: BLE001
            # Fallback for non-UTF-8 (e.g., latin-1 / cp1252) or irregular external CSVs
            df = _clean_dataframe_columns(pd.read_csv(path, encoding="latin-1", on_bad_lines="skip"))
            with duckdb.connect(str(target_db)) as conn:
                conn.register("_tmp_df", df)
                conn.execute(f'CREATE OR REPLACE TABLE "{stem}" AS SELECT * FROM _tmp_df')
                conn.unregister("_tmp_df")
                ingested.append(
                    {
                        "table_name": stem,
                        "rows": int(len(df)),
                        "columns": list(df.columns),
                        "source_file": path.name,
                    }
                )
            return ingested

    frames: list[tuple[str, pd.DataFrame]] = []
    if suffix in {".xlsx", ".xls"}:
        excel = pd.ExcelFile(path)
        for idx, sheet in enumerate(excel.sheet_names):
            df = pd.read_excel(excel, sheet_name=sheet)
            table_name = stem if len(excel.sheet_names) == 1 else f"{stem}_{_sanitize_identifier(sheet)}"
            if not table_name:
                table_name = f"{stem}_sheet_{idx}"
            frames.append((table_name, _clean_dataframe_columns(df)))
    else:
        raise ValueError(f"Unsupported tabular file type: {suffix}")

    with duckdb.connect(str(target_db)) as conn:
        for table_name, df in frames:
            conn.register("_tmp_df", df)
            conn.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM _tmp_df')
            conn.unregister("_tmp_df")
            ingested.append(
                {
                    "table_name": table_name,
                    "rows": int(len(df)),
                    "columns": list(df.columns),
                    "source_file": path.name,
                }
            )
    return ingested


def create_analytical_views(db_path: str | Path | None = None) -> list[str]:
    """Create unified DuckDB analytical views automatically for recognized multi-table datasets (e.g., Olist)."""
    target_db = Path(db_path) if db_path else settings.duckdb_path
    if not target_db.exists():
        return []

    created: list[str] = []
    with duckdb.connect(str(target_db)) as conn:
        tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
        required_olist = {"olist_orders_dataset", "olist_order_items_dataset", "olist_customers_dataset"}
        if required_olist.issubset(tables):
            has_products = "olist_products_dataset" in tables
            has_trans = "product_category_name_translation" in tables
            has_reviews = "olist_order_reviews_dataset" in tables

            if has_products and has_trans:
                cat_expr = "COALESCE(t.product_category_name_english, p.product_category_name, 'unknown')"
                product_joins = (
                    "LEFT JOIN olist_products_dataset p ON oi.product_id = p.product_id "
                    "LEFT JOIN product_category_name_translation t ON p.product_category_name = t.product_category_name"
                )
            elif has_products:
                cat_expr = "COALESCE(p.product_category_name, 'unknown')"
                product_joins = "LEFT JOIN olist_products_dataset p ON oi.product_id = p.product_id"
            else:
                cat_expr = "'unknown'"
                product_joins = ""

            if has_reviews:
                review_expr = "r.review_score"
                review_join = (
                    "LEFT JOIN ("
                    "SELECT order_id, AVG(TRY_CAST(review_score AS DOUBLE)) AS review_score "
                    "FROM olist_order_reviews_dataset GROUP BY order_id"
                    ") r ON o.order_id = r.order_id"
                )
            else:
                review_expr = "CAST(NULL AS DOUBLE)"
                review_join = ""

            view_sql = f"""
                CREATE OR REPLACE VIEW "sla_sales_retention_view" AS
                SELECT
                    o.order_id,
                    o.order_status,
                    strftime(TRY_CAST(o.order_purchase_timestamp AS TIMESTAMP), '%Y-%m') AS order_month,
                    TRY_CAST(o.order_purchase_timestamp AS DATE) AS order_date,
                    c.customer_unique_id,
                    c.customer_id,
                    c.customer_state AS region,
                    oi.seller_id,
                    {cat_expr} AS category,
                    TRY_CAST(oi.price AS DOUBLE) AS revenue,
                    TRY_CAST(oi.freight_value AS DOUBLE) AS freight_cost,
                    {review_expr} AS review_score,
                    DATE_DIFF(
                        'day',
                        TRY_CAST(o.order_estimated_delivery_date AS TIMESTAMP),
                        TRY_CAST(o.order_delivered_customer_date AS TIMESTAMP)
                    ) AS delivery_delay_days,
                    CASE
                        WHEN LOWER(o.order_status) = 'delivered'
                         AND TRY_CAST(o.order_delivered_customer_date AS TIMESTAMP) IS NOT NULL
                         AND TRY_CAST(o.order_estimated_delivery_date AS TIMESTAMP) IS NOT NULL
                        THEN CASE
                            WHEN TRY_CAST(o.order_delivered_customer_date AS TIMESTAMP)
                                 > TRY_CAST(o.order_estimated_delivery_date AS TIMESTAMP)
                            THEN 1 ELSE 0
                        END
                        ELSE NULL
                    END AS is_late_sla
                FROM olist_orders_dataset o
                INNER JOIN olist_order_items_dataset oi ON o.order_id = oi.order_id
                INNER JOIN olist_customers_dataset c ON o.customer_id = c.customer_id
                {product_joins}
                {review_join}
                WHERE COALESCE(LOWER(o.order_status), '') NOT IN ('canceled', 'unavailable')
            """
            conn.execute(view_sql)
            created.append("sla_sales_retention_view")

    return created


def ingest_folder(
    folder_path: str | Path,
    db_path: str | Path | None = None,
    skip_geolocation: bool = True,
) -> dict[str, Any]:
    """Ingest all CSV/Excel files in a local folder into DuckDB and build recognized analytical views."""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")

    files = sorted(
        f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in {".csv", ".xlsx", ".xls"}
    )
    ingested_tables: list[dict[str, Any]] = []
    skipped_names: list[str] = []

    for file_path in files:
        if skip_geolocation and "geolocation" in file_path.name.lower():
            skipped_names.append(file_path.name)
            continue
        ingested_tables.extend(ingest_tabular_file(file_path, db_path=db_path))

    created_views = create_analytical_views(db_path=db_path)
    return {"tables": ingested_tables, "views": created_views, "skipped": skipped_names}


def profile_duckdb_tables(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Profile all tables currently stored in DuckDB."""
    target_db = Path(db_path) if db_path else settings.duckdb_path
    if not target_db.exists():
        return []

    profiles: list[dict[str, Any]] = []
    with duckdb.connect(str(target_db), read_only=True) as conn:
        tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
        for table in tables:
            row_count = int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            desc_rows = conn.execute(f'DESCRIBE "{table}"').fetchall()
            columns_info: list[dict[str, Any]] = []
            for col_name, col_type, *_ in desc_rows:
                null_count = int(
                    conn.execute(f'SELECT COUNT(*) FROM "{table}" WHERE "{col_name}" IS NULL').fetchone()[0]
                )
                samples_raw = conn.execute(
                    f'SELECT DISTINCT "{col_name}" FROM "{table}" WHERE "{col_name}" IS NOT NULL LIMIT 3'
                ).fetchall()
                col_entry: dict[str, Any] = {
                    "name": col_name,
                    "type": col_type,
                    "nulls": null_count,
                    "samples": [str(r[0]) for r in samples_raw],
                }
                upper_type = col_type.upper()
                if any(t in upper_type for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "BIGINT", "HUGEINT")):
                    stats = conn.execute(
                        f'SELECT MIN("{col_name}"), MAX("{col_name}"), AVG("{col_name}") FROM "{table}"'
                    ).fetchone()
                    col_entry["min"] = float(stats[0]) if stats[0] is not None else None
                    col_entry["max"] = float(stats[1]) if stats[1] is not None else None
                    col_entry["mean"] = round(float(stats[2]), 2) if stats[2] is not None else None
                elif "DATE" in upper_type or "TIME" in upper_type:
                    stats = conn.execute(
                        f'SELECT MIN("{col_name}"), MAX("{col_name}") FROM "{table}"'
                    ).fetchone()
                    col_entry["min"] = str(stats[0]) if stats[0] is not None else None
                    col_entry["max"] = str(stats[1]) if stats[1] is not None else None

                columns_info.append(col_entry)

            profiles.append(
                {
                    "table_name": table,
                    "row_count": row_count,
                    "columns": columns_info,
                }
            )
    return profiles


def format_schema_for_prompt(profiles: list[dict[str, Any]], compact_threshold: int = 4) -> str:
    """Format DuckDB table profiles into a compact, LLM-friendly schema string."""
    if not profiles:
        return "No structured tables loaded in DuckDB."

    use_compact = len(profiles) > compact_threshold
    expanded_names = {"sla_sales_retention_view", "sales"}
    lines: list[str] = []
    for tbl in profiles:
        if use_compact and tbl["table_name"] not in expanded_names:
            col_list = ", ".join(f"{col['name']} ({col['type']})" for col in tbl["columns"])
            lines.append(f"Table `{tbl['table_name']}` ({tbl['row_count']} rows): {col_list}")
            continue
        lines.append(f"Table `{tbl['table_name']}` ({tbl['row_count']} rows):")
        for col in tbl["columns"]:
            extra = ""
            if "mean" in col and col["mean"] is not None:
                extra = f" | min={col['min']}, max={col['max']}, avg={col['mean']}"
            elif "min" in col and col["min"] is not None:
                extra = f" | range={col['min']}..{col['max']}"
            samples = ", ".join(col["samples"])
            lines.append(f"  - {col['name']} ({col['type']}){extra} | samples: [{samples}]")
    return "\n".join(lines)


def generate_first_look_brief(profiles: list[dict[str, Any]], doc_sources: list[str] | None = None) -> dict[str, Any]:
    """Generate an instant 'First Look' KPI brief and sector-aware starter questions from loaded data."""
    total_rows = sum(p["row_count"] for p in profiles)
    total_nulls = sum(c["nulls"] for p in profiles for c in p["columns"])
    table_names = [p["table_name"] for p in profiles]
    all_cols = " ".join(c["name"].lower() for p in profiles for c in p["columns"])

    starter_questions: list[str] = []
    if "is_late_sla" in all_cols or ("order_id" in all_cols and "freight" in all_cols):
        starter_questions.append("What is the total GMV, order count, AOV, and order-level late delivery rate?")
        starter_questions.append("Compare average review_score between on-time and late SLA orders and show a chart.")
        starter_questions.append("What percentage of customer_unique_id are repeat buyers (more than 1 distinct order_id)?")
    elif "attrition" in all_cols or "salary" in all_cols:
        starter_questions.append("Which departments have the highest attrition rate and average salary?")
        starter_questions.append("Show the salary distribution and outliers by department.")
    elif "patient" in all_cols or "readmi" in all_cols or "diagnosis" in all_cols:
        starter_questions.append("Which diagnoses have the highest readmission rate and average billing cost?")
        starter_questions.append("Compare wait times and total billing across departments or periods.")
    else:
        if table_names:
            starter_questions.append(f"Summarize the key metrics and trends in `{table_names[0]}`.")
        if any(k in all_cols for k in ("revenue", "sales", "amount", "price", "mrr")):
            starter_questions.append("Which periods, regions, or categories had the biggest revenue or margin changes?")
        if len(table_names) >= 2:
            starter_questions.append(f"Combine `{table_names[0]}` and `{table_names[1]}` to identify top-performing segments.")

    if doc_sources:
        starter_questions.append("What operational or financial explanations in the PDFs explain recent performance?")
    if not starter_questions:
        starter_questions.append("Upload a CSV, Excel, or PDF file to begin analyzing your business data.")

    return {
        "tables_loaded": len(profiles),
        "total_rows": total_rows,
        "total_nulls": total_nulls,
        "table_names": table_names,
        "doc_sources": doc_sources or [],
        "starter_questions": starter_questions[:4],
    }
