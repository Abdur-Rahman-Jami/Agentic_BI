"""Generate a realistic sample business bundle (CSV, Excel, PDF) for demos and tests."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from src.config import settings


def _write_minimal_text_pdf(output_path: Path, lines: list[str]) -> None:
    """Write a clean, valid single-page text PDF without extra external dependencies."""
    escaped = []
    for line in lines:
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        escaped.append(safe)

    stream_cmds = ["BT", "/F1 11 Tf", "50 750 Td", "15 TL"]
    for idx, text in enumerate(escaped):
        if idx == 0:
            stream_cmds.append(f"({text}) Tj")
        else:
            stream_cmds.append(f"T* ({text}) Tj")
    stream_cmds.append("ET")
    stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="replace")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        f"4 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
        + stream_bytes
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray()
    cursor = len(header)
    for obj in objects:
        offsets.append(cursor)
        body.extend(obj)
        cursor += len(obj)

    xref_pos = cursor
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")

    output_path.write_bytes(header + bytes(body) + b"".join(xref) + trailer)


def create_sample_bundle(target_dir: str | Path | None = None) -> dict[str, Path]:
    """Create `sales.csv`, `customers.xlsx`, and `quarterly_report.pdf` in target_dir."""
    out_dir = Path(target_dir) if target_dir else settings.sample_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)

    # 1. customers.xlsx (20 customers with Pareto 80/20 concentration)
    customers = []
    for i in range(1, 21):
        cid = f"CUST-{i:03d}"
        segment = "Enterprise" if i <= 5 else ("Mid-Market" if i <= 12 else "SMB")
        region = ["North America", "Europe", "APAC"][i % 3]
        acv = rng.randint(85000, 140000) if i <= 5 else (rng.randint(18000, 38000) if i <= 12 else rng.randint(4000, 12000))
        customers.append(
            {
                "customer_id": cid,
                "customer_name": f"Client {i:02d} Corp",
                "segment": segment,
                "region": region,
                "annual_contract_value": acv,
            }
        )
    customers_df = pd.DataFrame(customers)
    customers_path = out_dir / "customers.xlsx"
    customers_df.to_excel(customers_path, index=False)

    # 2. sales.csv (120 transactions across Q1-Q4 2025; Q3 has higher revenue but lower margin)
    categories = ["Cloud Software", "Electronics", "Analytics Add-on"]
    months_by_q = {
        "2025-Q1": ["2025-01-15", "2025-02-15", "2025-03-15"],
        "2025-Q2": ["2025-04-15", "2025-05-15", "2025-06-15"],
        "2025-Q3": ["2025-07-15", "2025-08-15", "2025-09-15"],
        "2025-Q4": ["2025-10-15", "2025-11-15", "2025-12-15"],
    }
    sales_rows = []
    for q_idx, (quarter, dates) in enumerate(months_by_q.items()):
        for i in range(30):
            cust = customers[i % 5] if i < 20 else customers[rng.randint(5, 19)]
            cat = categories[i % len(categories)]
            units = rng.randint(5, 25)
            base_rev = units * (420 if cat == "Electronics" else 310)
            if quarter == "2025-Q3":
                # Higher volume/revenue in Q3, but heavy discounting & freight cost spike
                revenue = round(base_rev * 1.18, 2)
                discount_pct = 18.0 if cat == "Electronics" else 12.0
                cogs = round(revenue * (0.78 if cat == "Electronics" else 0.66), 2)
            elif quarter == "2025-Q4":
                revenue = round(base_rev * 1.24, 2)
                discount_pct = 6.0
                cogs = round(revenue * 0.48, 2)
            else:
                revenue = round(base_rev * (1.0 + q_idx * 0.05), 2)
                discount_pct = 5.0
                cogs = round(revenue * 0.47, 2)

            sales_rows.append(
                {
                    "order_date": dates[i % 3],
                    "quarter": quarter,
                    "customer_id": cust["customer_id"],
                    "region": cust["region"],
                    "category": cat,
                    "units_sold": units,
                    "revenue": revenue,
                    "cogs": cogs,
                    "discount_pct": discount_pct,
                }
            )
    sales_path = out_dir / "sales.csv"
    pd.DataFrame(sales_rows).to_csv(sales_path, index=False)

    # 3. quarterly_report.pdf (Management commentary explaining Q3 margin drop)
    pdf_lines = [
        "ACME BI Corp - 2025 Quarterly Operations & Financial Review",
        "",
        "1. Executive Summary",
        "Total revenue grew steadily through 2025-Q3 and 2025-Q4, driven by Enterprise demand.",
        "However, gross margin compressed sharply in 2025-Q3 despite record order volume.",
        "",
        "2. Root Causes of 2025-Q3 Margin Compression",
        "- Port congestion in July-August forced expedited air-freight shipments for Electronics,",
        "  increasing cost of goods sold (COGS) by roughly 25 percentage points in Q3.",
        "- Sales teams offered 18% promotional discounts on Enterprise Electronics renewals",
        "  to lock in multi-year contracts ahead of competitor launches.",
        "",
        "3. Recovery & Q4 Outlook",
        "Sea-freight normalized in October (2025-Q4), and promotional discounting was capped at 6%.",
        "Management expects gross margin to rebound above 50% in Q4 and remain stable in 2026-Q1.",
    ]
    pdf_path = out_dir / "quarterly_report.pdf"
    _write_minimal_text_pdf(pdf_path, pdf_lines)

    return {
        "sales_csv": sales_path,
        "customers_xlsx": customers_path,
        "quarterly_report_pdf": pdf_path,
    }
