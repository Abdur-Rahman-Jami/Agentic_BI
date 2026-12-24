# Agentic_BI

A local-first AI business intelligence assistant that lets you drop in CSVs, Excel workbooks, and PDF reports, get an instant executive dashboard in under a second, and ask follow-up questions in plain English—without sending private company data to external servers.

Most "chat with your CSV" projects are thin wrappers around a cloud API that guess math and break on real files. **Agentic_BI** runs everything locally on consumer hardware (an **8 GB VRAM laptop GPU**, CPU-only, or an optional **Gemini API** toggle), separates LLM reasoning from deterministic SQL/Python math, and shows its work under every answer.

---

## Why I Built This

Traditional BI tools like Excel, SQL, and Power BI are great when schemas are fixed and data lives in clean tables. Real business problems rarely stay that neat—numbers live in spreadsheets while the *reasons* behind them sit inside quarterly PDFs and memos.

| Conventional BI | Agentic_BI |
| :--- | :--- |
| Structured tables only; PDFs read manually | Queries **structured tables (SQL)** and **PDFs (RAG)** together |
| Rebuild data models & visuals for each dataset | **Auto-profiles** any uploaded CSV/Excel and adapts KPIs & charts |
| Static filters and predefined queries | **Conversational agent** decides when to run SQL, RAG, math, or forecasts |
| Final chart only | **"How I got this" audit trail** with exact SQL & cited PDF chunks |

*(This complements—not replaces—classic Power BI dashboards. Human analysts still own data modeling, business framing, and verification.)*

---

## What You Get Out of the Box

### 1. Instant Sector-Aware Executive Dashboard (`< 1s`, zero LLM wait)
Load any dataset and the app automatically classifies the domain, builds Power BI-style top slicers (**Year**, **Region**, **Category**), and renders tailored KPI cards plus up to **11 interactive Plotly charts**:

* **Detected sectors:** E-Commerce & Retail, Finance & FP&A, Supply Chain & Logistics, Sales/Marketing & SaaS, HR & People Analytics, Healthcare & Clinical, Manufacturing & Operations, and General Business Analytics.
* **Auto-generated visuals:**
  * **Trends, Rates & Forecast:** Monthly/period trend line (auto-bucketing raw timestamps), margin or sector rate bar chart (e.g., SLA late %, attrition %, readmission %), and 2-period `statsmodels` forecast.
  * **Share, Breakdown & Pareto:** Top-10 category bar chart, donut share chart, Category × Period heatmap, and 80/20 Pareto concentration chart.
  * **Distribution, Outliers & Correlation:** Histogram, outlier box plot, and correlation scatter plot (automatically downsampled to 4,000 rows on large datasets so the browser stays fast).

### 2. Instant Chart Builder (`< 0.1s`)
Pick any loaded table and columns to build **8 chart types** on the fly without waiting for the LLM:
`Bar` · `Line` · `Area` · `Pie / Donut` · `Scatter` · `Histogram` · `Box Plot` · `Heatmap`

### 3. Hybrid AI Analyst Chat (No Code Dumps, Full Proof)
* **LangGraph tool routing** across read-only DuckDB SQL, Qdrant document search, Python analytics (`scipy` / `statsmodels`), forecasting, and pre-computed chart reuse (`get_precomputed_visual`).
* **Multi-turn memory** (keeps the last 4 turns so follow-ups like *"now break that down by region"* work naturally).
* **Practical guardrails:**
  * Read-only SQL validator (blocks `DROP`/`DELETE`/`INSERT`/multi-statements while allowing safe string filters like `WHERE category = 'Import'`).
  * Automatic SQL error retries and column-name recovery.
  * `finalize` fallback when hitting the 6-round tool cap so answers never come back blank.
  * Strict zero-code-blocks post-processing (only clean analyst text, Markdown tables, and real Plotly charts appear in chat).
  * *"Not enough evidence"* refusal when a question isn't supported by the loaded files.
* **Audit trail & export:** Every answer includes an expandable **🔎 How I got this** panel (exact SQL, Python outputs, cited PDF chunks, and latency) plus 1-click **Markdown (`.md`) Executive Report** export.

### 4. Tested on Real Data
* **Included sample bundle (`data/sample/`):** `sales.csv`, `customers.xlsx`, and `quarterly_report.pdf` for a 10-second demo.
* **Real Olist Brazilian E-Commerce dataset (`sla_sales_retention_view`):** Ingested 8 relational CSVs (~112k items) in **4.50s** and built the full dashboard in **2.69s** (pre-aggregating duplicate review rows, excluding `canceled`/`unavailable` orders, and evaluating SLA strictly on delivered orders):
  * **Total GMV:** `$15,735,527` · **Total Orders:** `98,199` · **AOV:** `$160.24`
  * **Unique Customers:** `94,983` · **Repeat Retention:** `3.04%` · **Late Delivery (Order):** `8.11%`
  * **Avg Review Score:** `4.12 / 5` (order-level) · **Freight Cost:** `$2,241,126`
* **Automated checks:** **22/22 `pytest` tests passing** + a **10-case golden evaluation benchmark** (`tests/eval_benchmark.py`).

---

## How It Works

```mermaid
flowchart LR
    U["CSV / Excel / PDF"] --> ING["Ingestion & Auto-Profiling"]
    ING -->|Streaming CSV + Views| DDB[("DuckDB")]
    ING -->|Docling + bge-small CPU| QDR[("Qdrant Local")]
    DDB --> DASH["Instant Dashboard\n(Slicers + KPIs + 11 Charts)"]
    QDR & DDB --> AG["LangGraph Agent\n(Ollama / Gemini)"]
    AG -->|SQL Guard + Python + RAG| UI["Streamlit UI\n(Charts + Audit Trail + .md Export)"]
```

---

## Hardware & Run Modes

No high-end GPU required—DuckDB, Qdrant, Docling, `bge-small-en-v1.5` embeddings, `statsmodels`, Plotly, and Streamlit all run on CPU. Only the LLM switches based on your machine via `.env`:

| Mode | Hardware | `.env` Setting | Notes |
| :--- | :--- | :--- | :--- |
| **Local GPU (Default)** | 8 GB+ VRAM (e.g. RTX 4060) | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5:7b` | ~4.7 GB VRAM; fast and 100% offline. |
| **CPU-Only / Low RAM** | No GPU, 8–16 GB RAM | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5:3b` | ~1.9 GB RAM; slower, 100% offline. |
| **Cloud Fallback** | Any laptop + internet | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...` | Free key from Google AI Studio; great for benchmarking. |

---

## Quick Start

### 1. Clone & Install Dependencies
```powershell
git clone <your-repo-url>
cd Agentic_BI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure `.env`
```powershell
Copy-Item .env.example .env
```
By default, all caches and databases (`HF_HOME`, DuckDB, Qdrant, uploads, reports) stay inside the project folder so your `C:` drive stays clean.

### 3. Install Ollama (for local mode)
Download from [ollama.com](https://ollama.com) (no account or paid plan needed), then pull a model:
```powershell
# Recommended for 8 GB VRAM
ollama pull qwen2.5:7b

# Lighter option for CPU-only machines
ollama pull qwen2.5:3b
```

### 4. Run the App
```powershell
streamlit run app.py
```
Open **`http://localhost:8501`**, click **🚀 Load Sample Business Bundle** in the sidebar (or upload your own CSV, Excel, or PDF files), and explore both tabs.

### 5. Run Tests & Benchmark
```powershell
# Offline unit tests (22 tests)
pytest -v

# Live 10-case golden benchmark (SQL, Join, Pareto, Forecast, Visual, RAG, Hybrid, Guardrail)
python -m tests.eval_benchmark --provider ollama
python -m tests.eval_benchmark --provider gemini
```

---

## Project Structure

```text
Agentic_BI/
├── app.py                        # Streamlit UI (Executive Dashboard + AI Analyst Chat)
├── data/
│   └── sample/                   # Small synthetic bundle (sales.csv, customers.xlsx, quarterly_report.pdf)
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

---

## What Is Excluded From GitHub

To keep the repository lightweight and private data safe, `.gitignore` excludes:
* `.venv/` (virtual environment) and Python/pytest caches
* `storage/` (local DuckDB files, Qdrant vector DB, HuggingFace/Docling model caches)
* `data/uploads/` (your private uploaded datasets)
* `outputs/` (generated reports) and `.env` (API keys/local config)

Anyone who clones the repo gets all source code, tests, `.env.example`, and the tiny `data/sample/` bundle so they can run it right away.

---

## Data Attribution & License Note

The sample files in `data/sample/` are synthetic. If testing with external datasets such as [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (CC BY-NC-SA 4.0) or [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (CC BY 4.0), please follow their respective licenses and keep raw uploads inside `data/uploads/` (gitignored).
