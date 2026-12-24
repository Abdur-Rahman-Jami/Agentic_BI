"""Read-only SQL validation and safe DuckDB execution."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb

from src.config import settings

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|LOAD|INSTALL)\b",
    re.IGNORECASE,
)
_ALLOWED_STARTS = ("SELECT", "WITH", "SHOW", "DESCRIBE", "EXPLAIN")


def validate_read_only_sql(sql: str) -> tuple[bool, str]:
    """Ensure SQL is a single read-only query."""
    if not sql or not sql.strip():
        return False, "SQL query is empty."

    # Strip SQL line/block comments before inspection
    stripped = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
    stripped = re.sub(r"/\*.*?\*/", "", stripped, flags=re.DOTALL).strip()

    # Allow a single trailing semicolon, reject multi-statement queries
    if stripped.endswith(";"):
        stripped = stripped[:-1].strip()

    # Strip single-quoted string literals before checking for semicolons or DDL/DML keywords
    without_literals = re.sub(r"'(?:''|[^'])*'", "''", stripped)
    if ";" in without_literals:
        return False, "Multiple SQL statements are not allowed."

    upper = stripped.upper()
    if not upper.startswith(_ALLOWED_STARTS):
        return False, f"Only read-only queries ({', '.join(_ALLOWED_STARTS)}) are allowed."

    match = _FORBIDDEN_KEYWORDS.search(without_literals)
    if match:
        return False, f"Forbidden SQL keyword detected: {match.group(1).upper()}."

    return True, "OK"


def execute_safe_sql(
    sql: str,
    db_path: str | Path | None = None,
    max_rows: int = 200,
) -> dict[str, Any]:
    """Validate and execute a read-only SQL query against DuckDB."""
    ok, reason = validate_read_only_sql(sql)
    if not ok:
        return {"ok": False, "sql": sql, "error": reason, "columns": [], "rows": [], "row_count": 0}

    target_db = Path(db_path) if db_path else settings.duckdb_path
    if not target_db.exists():
        return {
            "ok": False,
            "sql": sql,
            "error": "No structured database found. Please upload a CSV or Excel file first.",
            "columns": [],
            "rows": [],
            "row_count": 0,
        }

    try:
        with duckdb.connect(str(target_db), read_only=True) as conn:
            cursor = conn.execute(sql)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows_raw = cursor.fetchmany(max_rows)
            rows = [dict(zip(columns, r)) for r in rows_raw]
            return {
                "ok": True,
                "sql": sql,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
            }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "sql": sql,
            "error": str(exc),
            "columns": [],
            "rows": [],
            "row_count": 0,
        }
