<div align="center">

# Agentic_BI

**A local-first AI business intelligence assistant that turns raw CSV, Excel, and PDF files into instant executive dashboards and verified, cited answers—without sending private data to external servers.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-In--Process_SQL-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)
![Qdrant](https://img.shields.io/badge/Qdrant-Local_Vector_DB-DC244C?style=for-the-badge&logo=qdrant&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent_Workflow-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-qwen2.5%3A7b-000000?style=for-the-badge&logo=ollama&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-22%2F22_Passing-2EA043?style=for-the-badge&logo=pytest&logoColor=white)

<br/>

[Architecture](#system-architecture) · [Why Agentic_BI](#why-i-built-this) · [Agent Workflow](#langgraph-agent--guardrails) · [Sector Engine](#sector-aware-dashboard-engine) · [Olist Results](#tested-on-real-data-olist-e-commerce) · [Quick Start](#quick-start)

</div>

---

Most "chat with your CSV" repos are thin wrappers around a cloud API that guess arithmetic and break on real files. **Agentic_BI** runs locally on consumer hardware (an **8 GB VRAM laptop GPU**, CPU-only mode, or an optional **Gemini API** toggle), separates LLM reasoning from deterministic SQL/Python math, and shows the exact query and document proof under every answer.

---

## System Architecture

```mermaid
flowchart TB
    subgraph INPUT["1. Multi-Format Uploads"]
        CSV["CSV & Excel Files\n(single or folder batch)"]
        PDF["Financial PDFs & Memos\n(reports, statements)"]
    end

    subgraph ING["2. Local Ingestion & Storage"]
        STR["Streaming DuckDB Loader\n(read_csv_auto + latin-1 fallback)"]
        DOC["Docling Table Parser\n+ CPU bge-small-en-v1.5"]
        DDB[("DuckDB\n(Tables + Views + Profiles)")]
        QDR[("Qdrant Local Disk\n(Vector Chunks + Citations)")]
    end

    subgraph ENG["3. Dual Analytics Engine"]
        DASH["Instant Dashboard Engine\n(Sector KPIs + 11 Charts, <1s)"]
        AGENT["LangGraph AI Agent\n(Ollama qwen2.5:7b / Gemini)"]
        TOOLS["Deterministic Tools\n(Read-Only SQL + SciPy + Statsmodels)"]
    end

    subgraph UI["4. Interactive Delivery"]
        ST["Streamlit App\n(Slicers + Plotly Grid + 8-Type Builder)"]
        AUDIT["Trace Panel & Export\n(How I Got This + .md Report)"]
    end

    CSV --> STR --> DDB
    PDF --> DOC --> QDR
    DDB --> DASH --> ST
    DDB --> TOOLS
    QDR --> TOOLS
    AGENT <--> TOOLS
    AGENT --> ST
    ST --> AUDIT
```

---

## Why I Built This

Classic BI tools (Excel, SQL, Power BI) shine on fixed, clean schemas. Real business questions are messier—the numbers live in spreadsheets while the *reasons* behind them sit inside quarterly PDFs and operational memos.

| Dimension | Conventional BI | Agentic_BI |
| :--- | :--- | :--- |
| **Data scope** | Structured tables only; PDFs read manually | Queries **tabular SQL** and **PDF context (RAG)** together |
| **New datasets** | Rebuild data models & visuals per dataset | **Auto-profiles** any CSV/Excel and adapts KPIs & charts |
| **Interaction** | Static slicers and predefined queries | **Conversational agent** routes SQL, RAG, math, and forecasts |
| **Trust** | Final chart only | **Expandable audit trail** with exact SQL & cited PDF chunks |

> *This complements classic Power BI dashboards rather than replacing them—human analysts still own business framing, metric definitions, and validation.*

---

## LangGraph Agent & Guardrails

Small local models (7B) can hallucinate math, retry broken SQL indefinitely, or emit fake base64 images and raw scripts. **Agentic_BI** wraps the LLM in deterministic guardrails before anything reaches the screen:

```mermaid
flowchart LR
    Q["User Question\n(+ last 4 turns)"] --> AG["LangGraph Agent\n(Ollama / Gemini)"]
    AG -->|Tool call| T["BI Tools"]
    T --> SQL["query_sql\n(read-only guard + retry)"]
    T --> RAG["search_docs\n(Qdrant citations)"]
    T --> MATH["metrics / pareto /\nforecast_metric"]
    T --> VIS["get_precomputed_visual\n('all' or named) / create_chart"]
    SQL & RAG & MATH & VIS --> CHK{"Tool rounds < 6?"}
    CHK -->|Yes| AG
    CHK -->|No| FIN["finalize Node\n(no-tool summary)"]
    AG -->|Final text| POST["Post-Processor\n(strip code/base64 + chart fallback)"]
    FIN --> POST
    POST --> OUT["Executive Answer\n+ 2-Col Plotly Grid + Audit Trail"]
```

**Built-in safety rails:**
* **Read-only SQL validator** blocks `DROP`/`DELETE`/`INSERT`/multi-statements while allowing safe string filters like `WHERE category = 'Import'`.
* **Column-error recovery** returns `available_columns` so the agent fixes misspelled arguments instead of crashing.
* **No blank replies:** hitting `max_tool_rounds=6` drops any unanswered `tool_calls` and routes to a `finalize` summary node.
* **Zero code dumps in chat:** Ollama stop tokens + post-processing keep chat replies strictly to executive text, Markdown tables, and real interactive Plotly charts (exact SQL stays neatly in **How I got this**).
* **Evidence guardrail:** refuses with *"Not enough evidence"* when loaded files don't contain the answer.

---

## Sector-Aware Dashboard Engine

As soon as any CSV or Excel workbook loads, **Agentic_BI** inspects its columns, classifies the business domain, builds up to **3 Power BI-style top slicers** (**Year**, **Region**, **Category**), and renders tailored KPIs plus up to **11 interactive Plotly charts**—with **zero LLM wait**:

```mermaid
flowchart LR
    LOAD["Any Uploaded CSV / Excel"] --> DET["detect_dataset_domain()"]
    DET --> EC["E-Commerce & Retail\n(GMV, Orders, AOV, SLA, Retention)"]
    DET --> FIN["Finance & FP&A\n(Revenue, COGS, Margin, Avg Tx)"]
    DET --> HR["HR & People Analytics\n(Headcount, Salary, Attrition %)"]
    DET --> HC["Healthcare & Clinical\n(Admissions, Billing, Wait, Readmission %)"]
    DET --> OTH["Supply Chain / SaaS /\nManufacturing / General"]
    EC & FIN & HR & HC & OTH --> OUT["Slicers + KPI Cards\n+ Up to 11 Plotly Charts\n+ 8-Type Instant Builder"]
```

### Instant Chart Builder (`< 0.1s`)
Slice any loaded table and columns directly without waiting for the LLM across **8 chart types**:
`Bar` · `Line` · `Area` · `Pie / Donut` · `Scatter` · `Histogram` · `Box Plot` · `Heatmap`

---

## Tested on Real Data (Olist E-Commerce)

Verified against the real [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) dataset (**8 relational CSVs**, ~112k line items) via the auto-created `sla_sales_retention_view` (pre-aggregating duplicate review rows, excluding `canceled`/`unavailable` orders, and evaluating SLA strictly on `delivered` orders):

| Metric | Verified Value | Speed & Quality |
| :--- | :---: | :--- |
| **Total GMV** *(Items + Freight)* | `$15,735,527` | **Ingestion (8 CSVs + view):** `4.50s` |
| **Total Orders** *(non-canceled)* | `98,199` | **Dashboard (11 charts):** `2.69s` |
| **Avg Order Value (AOV)** | `$160.24` | **Automated Unit Tests:** `22 / 22 passing` |
| **Unique Customers / Retention** | `94,983` / `3.04%` | **Live Slicers:** `3 Years · 27 Regions · 74 Categories` |
| **Late Delivery Rate (Order SLA)** | `8.11%` | **Large-Table Plotting:** 4,000-row cap for snappy UI |
| **Avg Review Score (Order-Level)** | `4.12 / 5` | **Freight Cost:** `$2,241,126` |

*(Also includes a small synthetic `data/sample/` bundle—`sales.csv`, `customers.xlsx`, and `quarterly_report.pdf`—so anyone cloning the repo can test the full SQL + PDF RAG workflow in 10 seconds.)*

---

## Hardware & Run Modes

DuckDB, Qdrant, Docling, `bge-small-en-v1.5` embeddings, `statsmodels`, Plotly, and Streamlit **all run on CPU**. Only the LLM switches based on your machine via `.env`:

| Mode | Hardware | `.env` Setting | Notes |
| :--- | :--- | :--- | :--- |
| **Local GPU (Default)** | 8 GB+ VRAM (e.g. RTX 4060) | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5:7b` | ~4.7 GB VRAM; fast, 100% offline. |
| **CPU-Only / Low RAM** | No GPU, 8–16 GB RAM | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5:3b` | ~1.9 GB RAM; slower, 100% offline. |
| **Cloud Fallback** | Any laptop + internet | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...` | Free key from Google AI Studio; ideal for benchmarking. |

---

## Quick Start

### 1. Clone & Set Up Virtual Environment
```powershell
git clone https://github.com/Abdur-Rahman-Jami/Agentic_BI.git
cd Agentic_BI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure `.env`
```powershell
Copy-Item .env.example .env
```
All caches, databases, uploads, and reports stay inside the project folder so your `C:` drive stays clean.

### 3. Install Ollama *(for local mode)*
Download from [ollama.com](https://ollama.com) (no account or paid plan needed), then pull a model:
```powershell
# Recommended for 8 GB VRAM
ollama pull qwen2.5:7b

# Lighter option for CPU-only machines
ollama pull qwen2.5:3b
```

### 4. Launch the App
```powershell
streamlit run app.py
```
Open **`http://localhost:8501`**, click **Load Sample Business Bundle** in the sidebar (or upload your own CSV, Excel, or PDF files), and explore both tabs.

### 5. Run Tests & Golden Benchmark
```powershell
# Offline unit tests (22 tests)
pytest -v

# Live 10-case benchmark (SQL, Join, Pareto, Forecast, Visual, RAG, Hybrid, Guardrail)
python -m tests.eval_benchmark --provider ollama
python -m tests.eval_benchmark --provider gemini
```

---

<details>
<summary><b>📁 Project Structure</b></summary>

```text
Agentic_BI/
├── app.py                        # Streamlit UI (Executive Dashboard + AI Analyst Chat)
├── data/
│   └── sample/                   # Synthetic demo bundle (sales.csv, customers.xlsx, quarterly_report.pdf)
├── src/
│   ├── config.py                 # .env settings & local path management
│   ├── reporter.py               # Markdown (.md) Executive Report exporter
│   ├── ingestion/
│   │   ├── structured.py         # Streaming CSV/Excel -> DuckDB, folder loader, Olist view, profiler
│   │   ├── unstructured.py       # Docling PDF parser -> CPU bge-small embeddings -> Qdrant
│   │   └── sample_bundle.py      # Generates the sample demo bundle
│   ├── analytics/
│   │   ├── sql_guard.py          # Read-only SQL validator & safe DuckDB executor
│   │   ├── metrics.py            # Growth/margins, 80/20 Pareto, z-score anomalies, forecasting
│   │   ├── charts.py             # Plotly builders (bar, line, area, pie/donut, scatter, hist, box, heatmap)
│   │   └── dashboard.py          # Sector detection, adaptive KPIs, slicers & pre-computed chart suite
│   └── agent/
│       ├── llm_factory.py        # Ollama (local) & Gemini (cloud) provider factory
│       ├── tools.py              # LangChain BI tools + TraceRecorder + multi-chart reuse
│       └── graph.py              # LangGraph workflow, finalize fallback, chart/code cleanup
├── tests/                        # Stage 1–5 unit tests + 10-case eval_benchmark.py
├── .env.example                  # Safe configuration template
├── .gitignore                    # Excludes .venv/, storage/, data/uploads/, outputs/, .env
├── requirements.txt
└── ROADMAP.md
```

</details>

<details>
<summary><b>🧪 10-Case Golden Evaluation Benchmark</b></summary>

`tests/eval_benchmark.py` evaluates end-to-end reliability across:
1. `sql_quarterly_revenue` (SQL aggregation + DuckDB ground-truth total)
2. `sql_total_customers` (exact row count)
3. `sql_join_segment_revenue` (2-table SQL `JOIN`)
4. `sql_filter_category` (filtered SQL query)
5. `analytics_pareto` (80/20 concentration + chart)
6. `analytics_forecast` (2-period forecast + chart)
7. `visual_precomputed_reuse` (instant pre-computed chart attachment)
8. `rag_q3_margin_causes` (PDF retrieval & citations)
9. `hybrid_margin_and_forecast` (SQL + RAG + Forecast combined)
10. `guardrail_out_of_scope` (refusal when data is missing)

</details>

<details>
<summary><b>🚫 What Is Excluded From GitHub</b></summary>

`.gitignore` keeps the repo lightweight and private data safe by excluding:
* `.venv/` (virtual environment) and Python/pytest caches
* `storage/` (local DuckDB files, Qdrant vector DB, HuggingFace/Docling model weights)
* `data/uploads/` (your private or large raw datasets, such as the 120 MB Olist CSVs)
* `outputs/` (generated reports) and `.env` (API keys/local config)

Anyone cloning the repo gets all source code, tests, `.env.example`, and the tiny `data/sample/` bundle to run it out of the box.

</details>

---

## Data Attribution

Sample files in `data/sample/` are synthetic. External datasets used for validation—[Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (CC BY-NC-SA 4.0) and [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (CC BY 4.0)—are credited to their authors and kept locally in `data/uploads/` (gitignored).
