"""Executive report exporter (Markdown) for Agentic_BI conversations."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import settings


def build_markdown_report(
    conversation: list[dict[str, Any]],
    brief: dict[str, Any] | None = None,
    provider_label: str = "Local (Ollama)",
) -> str:
    """Format conversation history, SQL queries, and RAG citations into an Executive Report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# Agentic_BI — Executive Analysis Report",
        f"**Generated:** {timestamp} | **Model Provider:** {provider_label}",
        "",
    ]

    if brief:
        lines.extend(
            [
                "## Data Overview",
                f"- **Structured Tables:** {', '.join(brief.get('table_names', [])) or 'None'} ({brief.get('total_rows', 0)} total rows)",
                f"- **Indexed Documents:** {', '.join(brief.get('doc_sources', [])) or 'None'}",
                "",
            ]
        )

    lines.append("## Investigation Findings")
    if not conversation:
        lines.append("_No questions asked yet._")
    else:
        for idx, turn in enumerate(conversation, start=1):
            lines.append(f"### Q{idx}: {turn.get('question', '')}")
            lines.append("")
            lines.append(turn.get("answer", ""))
            lines.append("")

            sql_traces = turn.get("sql_traces", [])
            if sql_traces:
                lines.append("**Executed SQL:**")
                for st in sql_traces:
                    lines.append(f"```sql\n{st.get('sql', '').strip()}\n```")
            rag_traces = turn.get("rag_traces", [])
            cited = {
                hit.get("source", "unknown")
                for rt in rag_traces
                for hit in rt.get("hits", [])
            }
            if cited:
                lines.append(f"**Cited Documents:** {', '.join(sorted(cited))}")
            lines.append("---")

    return "\n".join(lines)


def save_markdown_report(
    report_md: str,
    reports_dir: str | Path | None = None,
    filename: str | None = None,
) -> Path:
    """Save the generated Markdown report to outputs/reports/."""
    out_dir = Path(reports_dir) if reports_dir else settings.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    name = filename or f"executive_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    path = out_dir / name
    path.write_text(report_md, encoding="utf-8")
    return path
