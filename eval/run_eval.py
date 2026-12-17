"""Retrieval ablation and unanswerable abstention evaluation script for RepoLens AI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent import run_agent
from app.chunker import chunk_repository
from app.config import Settings, get_settings
from app.embeddings import EmbeddingModel, get_embedding_model
from app.index import SearchResult, index_repository
from app.retrieve import (
    CrossEncoderReranker,
    get_reranker,
    retrieve_bm25,
    retrieve_dense,
    retrieve_hybrid,
    retrieve_hybrid_rrf,
)


def load_questions(path: Path | None = None) -> list[dict[str, Any]]:
    """Load evaluation questions from JSON."""
    target = path or (PROJECT_ROOT / "eval" / "questions.json")
    return json.loads(target.read_text(encoding="utf-8"))


def is_hit_at_k(
    results: Sequence[SearchResult],
    expected_file_path: str,
    k: int = 5,
) -> bool:
    """Return True if expected_file_path appears in the top k retrieved results."""
    if k <= 0:
        return False
    expected = expected_file_path.strip()
    for item in results[:k]:
        if item.metadata.get("file_path") == expected:
            return True
    return False


def compute_hit_at_k(
    evaluations: Sequence[tuple[Sequence[SearchResult], str]],
    k: int = 5,
) -> float:
    """Compute file-level Hit@k across a sequence of (results, expected_file_path) pairs."""
    if not evaluations:
        return 0.0
    hits = sum(1 for results, expected in evaluations if is_hit_at_k(results, expected, k=k))
    return hits / len(evaluations)


def is_chunk_hit_at_k(
    results: Sequence[SearchResult],
    expected_chunk_ids: Sequence[str],
    k: int = 5,
) -> bool:
    """Return True if any gold chunk ID appears in the top k retrieved results."""
    if k <= 0 or not expected_chunk_ids:
        return False
    gold = set(expected_chunk_ids)
    return any(item.chunk_id in gold for item in results[:k])


def compute_chunk_hit_at_k(
    evaluations: Sequence[tuple[Sequence[SearchResult], Sequence[str]]],
    k: int = 5,
) -> float:
    """Compute chunk-level Hit@k across (results, expected_chunk_ids) pairs."""
    if not evaluations:
        return 0.0
    hits = sum(
        1 for results, gold_ids in evaluations if is_chunk_hit_at_k(results, gold_ids, k=k)
    )
    return hits / len(evaluations)


def compute_recall_at_k(
    evaluations: Sequence[tuple[Sequence[SearchResult], Sequence[str]]],
    k: int = 5,
) -> float:
    """Compute average Recall@k across (results, expected_chunk_ids) pairs."""
    if not evaluations or k <= 0:
        return 0.0
    total = 0.0
    for results, gold_ids in evaluations:
        gold = set(gold_ids)
        if not gold:
            continue
        retrieved = {item.chunk_id for item in results[:k]}
        total += len(gold.intersection(retrieved)) / len(gold)
    return total / len(evaluations)


def compute_mrr_at_k(
    evaluations: Sequence[tuple[Sequence[SearchResult], Sequence[str]]],
    k: int = 5,
) -> float:
    """Compute Mean Reciprocal Rank @k across (results, expected_chunk_ids) pairs."""
    if not evaluations or k <= 0:
        return 0.0
    total = 0.0
    for results, gold_ids in evaluations:
        gold = set(gold_ids)
        if not gold:
            continue
        for rank, item in enumerate(results[:k], start=1):
            if item.chunk_id in gold:
                total += 1.0 / rank
                break
    return total / len(evaluations)


def _ensure_repositories_indexed(settings: Settings, embedder: EmbeddingModel) -> None:
    """Chunk and index repo-lens-ai and pallets/flask into persistent stores."""
    repo_paths = {
        "repo-lens-ai": PROJECT_ROOT,
        "pallets/flask": settings.repositories_dir / "pallets__flask",
    }
    for repo_name, repo_path in repo_paths.items():
        if not repo_path.exists():
            raise FileNotFoundError(
                f"Required repository '{repo_name}' not found at {repo_path}."
            )
        chunks = chunk_repository(repo_path, repository_name=repo_name, settings=settings)
        if repo_name == "repo-lens-ai":
            # Exclude cloned repositories stored under data/ from repo-lens-ai's own index.
            chunks = [c for c in chunks if not c.metadata.file_path.startswith("data/")]
        index_repository(repo_name, chunks, settings=settings, embedder=embedder)


def run_ablation(
    questions: Sequence[dict[str, Any]],
    settings: Settings | None = None,
    embedder: EmbeddingModel | None = None,
    reranker: CrossEncoderReranker | None = None,
    k: int = 5,
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Run 4-way retrieval ablation on dev and held_out answerable splits."""
    cfg = settings or get_settings()
    active_embedder = embedder or get_embedding_model(cfg)
    active_reranker = reranker or get_reranker(cfg)

    methods: dict[str, Callable[[str, str], list[SearchResult]]] = {
        "BM25 only": lambda repo, q: retrieve_bm25(repo, q, top_k=k, settings=cfg),
        "Dense only": lambda repo, q: retrieve_dense(
            repo, q, top_k=k, settings=cfg, embedder=active_embedder
        ),
        "Hybrid (RRF)": lambda repo, q: retrieve_hybrid_rrf(
            repo, q, top_k=k, settings=cfg, embedder=active_embedder
        ),
        "Hybrid (RRF + Rerank)": lambda repo, q: retrieve_hybrid(
            repo,
            q,
            top_k=k,
            settings=cfg,
            embedder=active_embedder,
            reranker=active_reranker,
        ),
    }

    report: dict[str, dict[str, dict[str, float | int]]] = {}
    for split_name in ("dev", "held_out"):
        split_questions = [
            q for q in questions if q.get("split") == split_name and q.get("answerable")
        ]
        report[split_name] = {}
        for method_name, fn in methods.items():
            retrieved_lists = [
                fn(q["repository"], q["question"]) for q in split_questions
            ]
            chunk_pairs = [
                (res, q.get("expected_chunk_ids", []))
                for res, q in zip(retrieved_lists, split_questions)
            ]
            file_pairs = [
                (res, q.get("expected_file_path", ""))
                for res, q in zip(retrieved_lists, split_questions)
            ]
            chunk_hits = sum(
                1 for res, gold in chunk_pairs if is_chunk_hit_at_k(res, gold, k=k)
            )
            file_hits = sum(
                1 for res, exp in file_pairs if is_hit_at_k(res, exp, k=k)
            )
            report[split_name][method_name] = {
                "n": len(split_questions),
                "chunk_hits": chunk_hits,
                "hit_at_5": compute_chunk_hit_at_k(chunk_pairs, k=k),
                "recall_at_5": compute_recall_at_k(chunk_pairs, k=k),
                "mrr_at_5": compute_mrr_at_k(chunk_pairs, k=k),
                "file_hits": file_hits,
                "file_hit_at_5": compute_hit_at_k(file_pairs, k=k),
            }

    return report


def evaluate_unanswerable_abstention(
    questions: Sequence[dict[str, Any]],
    settings: Settings | None = None,
    llm: Any | None = None,
    embedder: EmbeddingModel | None = None,
    reranker: CrossEncoderReranker | None = None,
    delay_seconds: float = 0.0,
) -> dict[str, Any]:
    """Evaluate LangGraph agent abstention accuracy on unanswerable questions."""
    cfg = settings or get_settings()
    unanswerable = [
        q for q in questions if q.get("split") == "unanswerable" or not q.get("answerable")
    ]
    if llm is None:
        has_key = bool(
            cfg.groq_api_key if cfg.llm_provider == "groq" else cfg.openai_api_key
        )
        if not has_key:
            return {
                "status": "skipped_no_api_key",
                "n": len(unanswerable),
                "abstained_count": 0,
                "abstention_accuracy": 0.0,
                "details": [],
            }

    details: list[dict[str, Any]] = []
    for idx, q in enumerate(unanswerable):
        if idx > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)
        resp = run_agent(
            repository_name=q["repository"],
            question=q["question"],
            settings=cfg,
            llm=llm,
            embedder=embedder,
            reranker=reranker,
        )
        details.append(
            {
                "id": q["id"],
                "repository": q["repository"],
                "abstained": resp.abstained,
                "citation_status": resp.citation_status,
                "citations_count": len(resp.citations),
                "step_count": resp.step_count,
                "tool_call_count": resp.tool_call_count,
                "final_answer_preview": resp.final_answer[:120],
            }
        )

    abstained_count = sum(1 for d in details if d["abstained"])
    total = len(details)
    return {
        "status": "completed",
        "n": total,
        "abstained_count": abstained_count,
        "abstention_accuracy": (abstained_count / total) if total else 0.0,
        "details": details,
    }


def format_report_table(report: dict[str, dict[str, dict[str, float | int]]]) -> str:
    """Format the retrieval ablation report as a readable table."""
    lines: list[str] = []
    for split_name, methods in report.items():
        sample_count = next(iter(methods.values()))["n"] if methods else 0
        lines.append(f"\n=== Split: {split_name} (n={sample_count} answerable questions) ===")
        lines.append(
            f"{'Method':<24} | {'Chunk Hits':<10} | {'Hit@5':<8} | {'Recall@5':<8} | {'MRR@5':<8} | {'File Hit@5':<10}"
        )
        lines.append("-" * 82)
        for method_name, stats in methods.items():
            hits = f"{stats['chunk_hits']}/{stats['n']}"
            hit_pct = f"{stats['hit_at_5']:.2%}"
            rec_pct = f"{stats['recall_at_5']:.2%}"
            mrr_val = f"{stats['mrr_at_5']:.4f}"
            file_pct = f"{stats['file_hit_at_5']:.2%}"
            lines.append(
                f"{method_name:<24} | {hits:<10} | {hit_pct:<8} | {rec_pct:<8} | {mrr_val:<8} | {file_pct:<10}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the 60-question retrieval ablation and optional unanswerable abstention check."""
    parser = argparse.ArgumentParser(description="Run RepoLens AI retrieval evaluation.")
    parser.add_argument(
        "--with-abstention",
        action="store_true",
        help="Also run live LangGraph agent abstention evaluation on unanswerable questions.",
    )
    parser.add_argument(
        "--abstention-delay",
        type=float,
        default=3.0,
        help="Seconds to pause between live abstention queries to respect rate limits.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    embedder = get_embedding_model(settings)
    reranker = get_reranker(settings)

    questions = load_questions()
    _ensure_repositories_indexed(settings, embedder)
    report = run_ablation(
        questions,
        settings=settings,
        embedder=embedder,
        reranker=reranker,
        k=5,
    )
    print(format_report_table(report))

    if args.with_abstention:
        abstention = evaluate_unanswerable_abstention(
            questions,
            settings=settings,
            embedder=embedder,
            reranker=reranker,
            delay_seconds=args.abstention_delay,
        )
        print(
            f"\n=== Unanswerable Abstention (n={abstention['n']}, status={abstention['status']}) ==="
        )
        if abstention["status"] == "completed":
            print(
                f"Abstained: {abstention['abstained_count']}/{abstention['n']} "
                f"({abstention['abstention_accuracy']:.2%})"
            )
            for item in abstention["details"]:
                print(
                    f"  {item['id']} ({item['repository']}): abstained={item['abstained']} "
                    f"citation_status={item['citation_status']} answer={item['final_answer_preview']!r}"
                )

    unverified = [q["id"] for q in questions if not q.get("verified", False)]
    if unverified:
        print(
            f"\nNote: {len(unverified)} questions still require manual gold-label verification: "
            + ", ".join(unverified)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
