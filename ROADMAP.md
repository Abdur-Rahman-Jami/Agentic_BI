# Agentic_BI — Project Roadmap & System Pipeline

**Agentic_BI** is a 100% local-first, privacy-preserving Agentic AI Business Intelligence platform built for consumer hardware (tuned for an **RTX 4060 8 GB VRAM**, with CPU-only and optional **Gemini API** fallback modes).

---

## 1. End-to-End Architecture & Pipeline

```mermaid
flowchart LR
    U["User Uploads\n(CSV, Excel, PDF)"] --> ING["Ingestion & Profiling Layer"]
    ING -->|Structured Tables| DDB[("DuckDB\n(In-Process SQL)")]
    ING -->|Schema + KPI Stats| PROF["Auto-Profiler\n('First Look' Brief)"]
    ING -->|Docling PDF/Tables| CHUNK["Chunker +\nbge-small-en-v1.5 (CPU)"]
    CHUNK -->|Vectors + Metadata| QDR[("Qdrant\n(Local Disk Mode)")]

    Q["User Question"] --> LG["LangGraph Agent Router\n(Ollama qwen2.5:7b / Gemini)"]
    LG -->|NL-to-SQL + Retry| SQL["Read-Only SQL Tool"] --> DDB
    LG -->|Semantic Search| RAG["RAG Citation Tool"] --> QDR
    LG -->|Math / Pareto / Anomaly| PY["Deterministic Python\n(scipy / pandas)"]
    LG -->|Time-Series| FC["Forecasting Tool\n(statsmodels)"]
    LG -->|Visuals| PLT["Plotly Chart Builder"]

    SQL & RAG & PY & FC & PLT --> SYN["Grounded Synthesis\n+ Evidence Guardrail"]
    SYN --> UI["Streamlit UI\n(Chat + Charts + 'How I got this' Trace)"]
    UI --> EXP["One-Click Executive Report\n(Markdown / HTML)"]
```

---

## 2. Core Pipeline Stages

1. **Ingestion & Storage Pipeline:**
   * **Structured (`.csv`, `.xlsx`):** Loaded into **DuckDB** with automatic schema profiling (column types, null counts, min/max, date ranges, and starter KPIs).
   * **Unstructured (`.pdf`):** Parsed with **Docling** to preserve multi-column layouts and financial statement tables, chunked, embedded on CPU via `BAAI/bge-small-en-v1.5`, and persisted to **Qdrant** local disk mode.
2. **Agentic Reasoning Pipeline (LangGraph):**
   * Routes each question to one or more deterministic tools (`query_sql`, `search_docs`, `analyze_metrics`, `forecast_trend`, `create_chart`).
   * **SQL Self-Correction Loop:** Read-only SQL guardrails block mutating statements (`DROP`, `DELETE`, `UPDATE`, `INSERT`); syntax/schema errors feed back to the LLM for automatic retry.
   * **Evidence Guardrail:** If neither DuckDB nor Qdrant returns relevant evidence, the agent explicitly reports insufficient data rather than guessing.
3. **Traceability & Reporting:**
   * Every response records exact SQL queries, Python tool outputs, and cited PDF chunks in an expandable **"How I got this"** panel.
   * Conversations can be exported as a clean **Markdown/HTML Executive Report**.

---

## 3. Hardware & Run Modes

| Mode | Hardware Requirement | Configuration (`.env`) | Notes |
| :--- | :--- | :--- | :--- |
| **Local GPU (Default)** | 8 GB VRAM (e.g., RTX 4060) | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5:7b` | ~4.7 GB VRAM; fast, 100% offline. |
| **Low-End / CPU-Only** | No GPU, 8–16 GB RAM | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5:3b` | ~1.9 GB RAM; slower, 100% offline. |
| **Zero-Hardware Cloud** | Any PC + Internet | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...` | Free Google AI Studio key; ideal for benchmarking. |

---

## 4. Six-Stage Build Plan

| Stage | Focus | Deliverables | Done Looks Like |
| :--- | :--- | :--- | :--- |
| **Stage 1** | **Scaffolding & Local Env** | Folder layout, `.gitignore`, `.env`, `config.py`, `requirements.txt`, `README.md`, `.venv` | `.venv` active, deps installed, all caches/DBs pinned inside project folder. |
| **Stage 2** | **Ingestion & Storage** | DuckDB loader, auto-profiler, Docling + `bge-small` + Qdrant pipeline, sample bundle | Sample CSV/Excel/PDF ingest cleanly and pass SQL + vector search tests. |
| **Stage 3** | **Analytics & Guardrails** | Read-only SQL executor, financial math (YoY, margins, Pareto), `statsmodels` forecast, Plotly builders | Unit tests pass deterministically without an LLM. |
| **Stage 4** | **LangGraph Agent** | Ollama + Gemini provider factory, LangGraph tool router, SQL retry loop, trace collector | Hybrid question triggers SQL + RAG + Python and returns cited answer. |
| **Stage 5** | **Streamlit UI & Export** | Upload sidebar, "Load Sample Data", "First Look" KPI brief, inline Plotly, trace panel, report export | Interactive app runs end-to-end on `localhost:8501`. |
| **Stage 6** | **Evaluation & Polish** | `pytest` golden benchmark (SQL accuracy, retrieval hit rate, latency, Local vs. Gemini) + final `README.md` | Benchmark passes and repo is clean for GitHub. |
