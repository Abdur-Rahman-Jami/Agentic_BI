"""Tests for sector-aware Executive Dashboard KPIs and adaptive Plotly chart generation."""

from pathlib import Path

import pandas as pd

from src.analytics.dashboard import build_auto_dashboard, detect_dataset_domain
from src.ingestion.sample_bundle import create_sample_bundle
from src.ingestion.structured import format_schema_for_prompt, ingest_folder, ingest_tabular_file, profile_duckdb_tables


def test_auto_dashboard_on_sample_bundle(tmp_path: Path):
    """Dashboard builds sector KPIs and the full Data Analyst chart suite on sample business bundle."""
    bundle = create_sample_bundle(tmp_path / "sample")
    db_path = tmp_path / "dash.duckdb"
    ingest_tabular_file(bundle["sales_csv"], db_path=db_path)

    dash = build_auto_dashboard(db_path=db_path)
    assert dash["domain"] == "Finance & FP&A"
    assert len(dash["kpis"]) >= 5
    assert len(dash["charts"]) >= 8
    for expected in (
        "Revenue Trend",
        "Margin by Period",
        "Category Breakdown",
        "Revenue Share (Donut)",
        "Category x Period Heatmap",
        "Customer Pareto (80/20)",
        "Revenue Distribution",
        "Revenue Outliers by Category",
        "Correlation Scatter",
        "Revenue Forecast",
    ):
        assert expected in dash["chart_map"]
        assert expected in dash["summary_text"]


def test_auto_dashboard_on_custom_csv(tmp_path: Path):
    """Dashboard adapts cleanly to arbitrary CSV schemas without crashing."""
    csv_path = tmp_path / "inventory.csv"
    pd.DataFrame({"warehouse": ["East", "West"], "stock_units": [120, 85]}).to_csv(csv_path, index=False)
    db_path = tmp_path / "custom.duckdb"
    ingest_tabular_file(csv_path, db_path=db_path)

    dash = build_auto_dashboard(db_path=db_path)
    assert dash["domain"] == "Supply Chain & Logistics"
    assert len(dash["kpis"]) >= 4
    assert len(dash["charts"]) >= 2


def test_auto_dashboard_primary_table_selector(tmp_path: Path):
    """Dashboard can switch to any loaded table via primary_table."""
    bundle = create_sample_bundle(tmp_path / "sample")
    db_path = tmp_path / "multi.duckdb"
    ingest_tabular_file(bundle["sales_csv"], db_path=db_path)
    ingest_tabular_file(bundle["customers_xlsx"], db_path=db_path)

    dash_cust = build_auto_dashboard(db_path=db_path, primary_table="customers")
    assert any("customers" in k["value"] or "Unique" in k["label"] for k in dash_cust["kpis"])
    assert len(dash_cust["charts"]) >= 1


def test_olist_style_folder_ingestion_view_and_compact_schema(tmp_path: Path):
    """ingest_folder creates sla_sales_retention_view with full E-Commerce KPIs and compact schema."""
    folder = tmp_path / "olist_mini"
    folder.mkdir()
    pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in range(30)],
            "customer_id": [f"c{i}" for i in range(30)],
            "order_status": [
                "canceled" if i == 29 else ("shipped" if i == 28 else "delivered")
                for i in range(30)
            ],
            "order_purchase_timestamp": [f"2018-0{(i % 6) + 1}-{(i % 25) + 1:02d} 10:00:00" for i in range(30)],
            "order_estimated_delivery_date": [f"2018-0{(i % 6) + 1}-{(i % 25) + 1:02d} 12:00:00" for i in range(30)],
            "order_delivered_customer_date": [
                "" if i in {28, 29} else (
                    f"2018-0{(i % 6) + 1}-{(i % 25) + 3:02d} 12:00:00" if i % 5 == 0 else f"2018-0{(i % 6) + 1}-{(i % 25) + 1:02d} 11:00:00"
                )
                for i in range(30)
            ],
        }
    ).to_csv(folder / "olist_orders_dataset.csv", index=False)
    pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in range(30)],
            "product_id": [f"p{i % 3}" for i in range(30)],
            "seller_id": [f"s{i % 4}" for i in range(30)],
            "price": [100.0 + i * 5 for i in range(30)],
            "freight_value": [15.0 + (i % 5) for i in range(30)],
        }
    ).to_csv(folder / "olist_order_items_dataset.csv", index=False)
    pd.DataFrame(
        {
            "customer_id": [f"c{i}" for i in range(30)],
            "customer_unique_id": [f"u{i % 10}" for i in range(30)],
            "customer_state": ["SP" if i % 2 == 0 else "RJ" for i in range(30)],
        }
    ).to_csv(folder / "olist_customers_dataset.csv", index=False)
    pd.DataFrame(
        {
            "product_id": ["p0", "p1", "p2"],
            "product_category_name": ["beleza_saude", "eletronicos", "esporte_lazer"],
        }
    ).to_csv(folder / "olist_products_dataset.csv", index=False)
    pd.DataFrame(
        {
            "product_category_name": ["beleza_saude", "eletronicos", "esporte_lazer"],
            "product_category_name_english": ["health_beauty", "electronics", "sports_leisure"],
        }
    ).to_csv(folder / "product_category_name_translation.csv", index=False)
    pd.DataFrame(
        {
            "review_id": [f"r{i}" for i in range(30)],
            "order_id": [f"o{i}" for i in range(30)],
            "review_score": [5 if i % 5 != 0 else 2 for i in range(30)],
        }
    ).to_csv(folder / "olist_order_reviews_dataset.csv", index=False)

    db_path = tmp_path / "olist.duckdb"
    info = ingest_folder(folder, db_path=db_path)
    assert "sla_sales_retention_view" in info["views"]

    profiles = profile_duckdb_tables(db_path=db_path)
    compact_text = format_schema_for_prompt(profiles, compact_threshold=4)
    assert "Table `sla_sales_retention_view`" in compact_text

    dash = build_auto_dashboard(db_path=db_path)
    assert dash["domain"] == "E-Commerce & Retail"
    kpi_map = {k["label"]: k["value"] for k in dash["kpis"]}
    for required in (
        "Total GMV",
        "Total Orders",
        "Avg Order Value (AOV)",
        "Repeat Retention",
        "Late Delivery (Order)",
        "Avg Review Score",
    ):
        assert required in kpi_map, f"Missing {required} in {kpi_map}"
    # 29 non-canceled orders (o29 excluded), 6 late out of 28 delivered orders (o28 shipped has NULL is_late_sla)
    assert kpi_map["Total Orders"] == "29"
    assert kpi_map["Late Delivery (Order)"] == f"{6 / 28 * 100:.2f}%"
    assert len(dash["charts"]) >= 8


def test_hr_and_healthcare_sector_dashboards(tmp_path: Path):
    """HR and Healthcare datasets auto-detect their sectors, compute domain KPIs, and plot charts."""
    # HR dataset
    hr_csv = tmp_path / "employees.csv"
    pd.DataFrame(
        {
            "employee_id": [f"E{i}" for i in range(10)],
            "department": ["Eng", "Sales", "Eng", "HR", "Sales"] * 2,
            "salary": [90000, 75000, 110000, 65000, 80000, 95000, 72000, 120000, 68000, 82000],
            "years_exp": [2, 3, 6, 4, 5, 3, 2, 8, 5, 4],
            "attrition": ["No", "Yes", "No", "No", "Yes", "No", "No", "No", "Yes", "No"],
        }
    ).to_csv(hr_csv, index=False)
    hr_db = tmp_path / "hr.duckdb"
    ingest_tabular_file(hr_csv, db_path=hr_db)
    hr_dash = build_auto_dashboard(db_path=hr_db)
    assert hr_dash["domain"] == "HR & People Analytics"
    hr_labels = {k["label"] for k in hr_dash["kpis"]}
    assert "Headcount" in hr_labels
    assert "Avg Salary" in hr_labels
    assert "Attrition Rate" in hr_labels
    assert len(hr_dash["charts"]) >= 4

    # Healthcare dataset
    hc_csv = tmp_path / "patients.csv"
    pd.DataFrame(
        {
            "patient_id": [f"P{i}" for i in range(10)],
            "admission_date": [f"2025-0{(i % 5) + 1}-10" for i in range(10)],
            "diagnosis": ["Flu", "Cardiac", "Ortho", "Flu", "Cardiac"] * 2,
            "wait_time_mins": [20, 45, 30, 15, 50, 25, 40, 35, 18, 60],
            "billing_amount": [1200, 8500, 4200, 1100, 9100, 1300, 7900, 4500, 1050, 8800],
            "readmitted": [0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
        }
    ).to_csv(hc_csv, index=False)
    hc_db = tmp_path / "hc.duckdb"
    ingest_tabular_file(hc_csv, db_path=hc_db)
    hc_dash = build_auto_dashboard(db_path=hc_db)
    assert hc_dash["domain"] == "Healthcare & Clinical"
    hc_labels = {k["label"] for k in hc_dash["kpis"]}
    assert "Total Admissions" in hc_labels
    assert "Readmission Rate" in hc_labels
    assert len(hc_dash["charts"]) >= 4
    assert detect_dataset_domain(["machine_id", "defect_rate", "downtime_hrs"]) == "Manufacturing & Operations"


def test_order_level_review_and_dynamic_slicers(tmp_path: Path):
    """Order-level Avg Review Score avoids multi-item bias and top slicers filter KPIs cleanly."""
    csv_path = tmp_path / "orders_slicer.csv"
    # Order o1 has 3 items with review 1.0; order o2 has 1 item with review 5.0
    # Order-level average MUST be (1.0 + 5.0) / 2 = 3.00 (not item-level 8.0 / 4 = 2.00)
    pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o1", "o2"],
            "order_date": ["2017-05-01", "2017-05-01", "2017-05-01", "2018-03-10"],
            "customer_unique_id": ["u1", "u1", "u1", "u2"],
            "region": ["SP", "SP", "SP", "RJ"],
            "category": ["tech", "tech", "tech", "home"],
            "price": [100.0, 100.0, 100.0, 200.0],
            "freight_value": [10.0, 10.0, 10.0, 20.0],
            "review_score": [1.0, 1.0, 1.0, 5.0],
            "is_late_sla": [1, 1, 1, 0],
        }
    ).to_csv(csv_path, index=False)
    db_path = tmp_path / "slicer.duckdb"
    ingest_tabular_file(csv_path, db_path=db_path)

    full = build_auto_dashboard(db_path=db_path)
    full_kpis = {k["label"]: k["value"] for k in full["kpis"]}
    assert full_kpis["Avg Review Score"] == "3.00 / 5"
    assert "Year" in full["filter_options"]
    assert "region" in full["filter_options"]
    assert "category" in full["filter_options"]

    # Filter to SP (only order o1)
    sp_dash = build_auto_dashboard(db_path=db_path, filters={"region": "SP", "Year": "2017"})
    sp_kpis = {k["label"]: k["value"] for k in sp_dash["kpis"]}
    assert sp_kpis["Total Orders"] == "1"
    assert sp_kpis["Avg Review Score"] == "1.00 / 5"

    # Impossible combination returns empty cleanly without crashing
    empty_dash = build_auto_dashboard(db_path=db_path, filters={"region": "SP", "Year": "2018"})
    assert empty_dash["kpis"] == []
    assert empty_dash["charts"] == []
