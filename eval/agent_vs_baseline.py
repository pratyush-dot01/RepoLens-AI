"""Compare plain retrieval-augmented baseline vs RepoLens AI LangGraph agent."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent import _create_default_llm, run_agent
from app.config import Settings, get_settings
from app.retrieve import retrieve_hybrid


def run_plain_baseline(
    repository_name: str,
    question: str,
    settings: Settings,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Single-shot retrieval + generation baseline without LangGraph or citation verification."""
    chunks = retrieve_hybrid(repository_name, question, top_k=settings.final_top_k, settings=settings)
    context = "\n\n".join(
        f"[{c.metadata.get('file_path')}:{c.metadata.get('start_line')}-{c.metadata.get('end_line')}]\n{c.text}"
        for c in chunks
    )
    if llm is None:
        llm = _create_default_llm(settings)
    resp = llm.invoke(
        [
            SystemMessage(content="Answer the question using the provided repository snippets."),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
        ]
    )
    cited_files = [str(c.metadata.get("file_path", "")) for c in chunks]
    return {
        "answer": str(getattr(resp, "content", resp)),
        "cited_files": cited_files,
        "abstained": False,
        "citation_status": "unverified",
    }


def generate_grading_sheet(
    questions_path: Path | None = None,
    output_csv: Path | None = None,
    settings: Settings | None = None,
) -> Path:
    """Run baseline vs agent (if OPENAI_API_KEY is set) and export eval/manual_grades.csv."""
    cfg = settings or get_settings()
    q_path = questions_path or (PROJECT_ROOT / "eval" / "questions.json")
    out_path = output_csv or (PROJECT_ROOT / "eval" / "manual_grades.csv")
    questions = json.loads(q_path.read_text(encoding="utf-8"))

    has_key = bool(
        cfg.groq_api_key if cfg.llm_provider == "groq" else cfg.openai_api_key
    )
    fieldnames = [
        "question_id",
        "split",
        "repository",
        "answerable",
        "question",
        "expected_file_path",
        "system",
        "execution_status",
        "citation_hit",
        "citation_validity",
        "abstained",
        "abstention_correct",
        "answer_correctness",
        "evidence_quality",
        "notes",
    ]

    rows: list[dict[str, Any]] = []
    for q in questions:
        for system_name in ("baseline", "agent"):
            if not has_key:
                rows.append(
                    {
                        "question_id": q["id"],
                        "split": q["split"],
                        "repository": q["repository"],
                        "answerable": q["answerable"],
                        "question": q["question"],
                        "expected_file_path": q.get("expected_file_path", ""),
                        "system": system_name,
                        "execution_status": "SKIPPED_NO_OPENAI_KEY",
                        "citation_hit": "UNGRADED",
                        "citation_validity": "UNGRADED",
                        "abstained": "UNGRADED",
                        "abstention_correct": "UNGRADED",
                        "answer_correctness": "UNGRADED",
                        "evidence_quality": "UNGRADED",
                        "notes": "Requires OPENAI_API_KEY for live LLM evaluation.",
                    }
                )
                continue

            if system_name == "baseline":
                res = run_plain_baseline(q["repository"], q["question"], settings=cfg)
                cit_hit = (
                    q.get("expected_file_path", "") in res["cited_files"]
                    if q["answerable"]
                    else "N/A"
                )
                rows.append(
                    {
                        "question_id": q["id"],
                        "split": q["split"],
                        "repository": q["repository"],
                        "answerable": q["answerable"],
                        "question": q["question"],
                        "expected_file_path": q.get("expected_file_path", ""),
                        "system": "baseline",
                        "execution_status": "EXECUTED",
                        "citation_hit": cit_hit,
                        "citation_validity": "unverified",
                        "abstained": res["abstained"],
                        "abstention_correct": (not res["abstained"]) if q["answerable"] else res["abstained"],
                        "answer_correctness": "UNGRADED",
                        "evidence_quality": "UNGRADED",
                        "notes": "",
                    }
                )
            else:
                agent_res = run_agent(q["repository"], q["question"], settings=cfg)
                cited = [c.file_path for c in agent_res.citations]
                cit_hit = (
                    q.get("expected_file_path", "") in cited
                    if q["answerable"]
                    else "N/A"
                )
                rows.append(
                    {
                        "question_id": q["id"],
                        "split": q["split"],
                        "repository": q["repository"],
                        "answerable": q["answerable"],
                        "question": q["question"],
                        "expected_file_path": q.get("expected_file_path", ""),
                        "system": "agent",
                        "execution_status": "EXECUTED",
                        "citation_hit": cit_hit,
                        "citation_validity": agent_res.citation_status,
                        "abstained": agent_res.abstained,
                        "abstention_correct": (not agent_res.abstained) if q["answerable"] else agent_res.abstained,
                        "answer_correctness": "UNGRADED",
                        "evidence_quality": "UNGRADED",
                        "notes": "",
                    }
                )

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def main() -> int:
    out = generate_grading_sheet()
    cfg = get_settings()
    if cfg.openai_api_key:
        print(f"Executed live comparison and wrote grading sheet to {out}")
    else:
        print(f"OPENAI_API_KEY is unset; wrote ungraded template to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
