"""Tests for the FastAPI backend and repository service layer."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.agent import AgentResponse
from app.api import app
from app.citations import Citation
from app.config import Settings, get_settings
from app.index import IndexStats
from app.ingest import CloneFailedError, CloneTimeoutError
from app.service import IndexSummary, index_repository_from_url


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        repositories_dir=tmp_path / "repositories",
        max_repo_size_mb=100,
        clone_timeout_seconds=30,
        chroma_dir=tmp_path / "chroma",
        bm25_dir=tmp_path / "bm25",
    )


def _client_with_settings(settings: Settings) -> TestClient:
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_health_endpoint(tmp_path: Path) -> None:
    """GET /health returns ok status."""
    client = _client_with_settings(_make_settings(tmp_path))
    try:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "service": "repolens-ai"}
    finally:
        app.dependency_overrides.clear()


def test_index_invalid_github_url_and_failures(tmp_path: Path) -> None:
    """POST /repositories/index rejects invalid URLs and maps clone failures cleanly."""
    settings = _make_settings(tmp_path)
    client = _client_with_settings(settings)
    try:
        bad = client.post("/repositories/index", json={"url": "https://gitlab.com/a/b"})
        assert bad.status_code == 400

        with patch("app.service.ingest_repository", side_effect=CloneFailedError("not found")):
            failed = client.post(
                "/repositories/index",
                json={"url": "https://github.com/octocat/missing"},
            )
            assert failed.status_code == 502

        with patch("app.service.ingest_repository", side_effect=CloneTimeoutError("timed out")):
            timeout = client.post(
                "/repositories/index",
                json={"url": "https://github.com/octocat/slow"},
            )
            assert timeout.status_code == 504
    finally:
        app.dependency_overrides.clear()


def test_index_repository_success_and_status(tmp_path: Path) -> None:
    """POST /repositories/index and GET /repositories/{repo_id}/status work end-to-end."""
    settings = _make_settings(tmp_path)
    repo_dir = settings.repositories_dir / "octocat__demo"
    (repo_dir / "app").mkdir(parents=True, exist_ok=True)
    (repo_dir / "app" / "main.py").write_text("def hello():\n    return 'hi'\n", encoding="utf-8")

    client = _client_with_settings(settings)
    try:
        before = client.get("/repositories/octocat/other/status")
        assert before.status_code == 200
        assert before.json()["cloned"] is False
        assert before.json()["indexed"] is False

        with patch(
            "app.api.index_repository_from_url",
            return_value=IndexSummary(
                repo_id="octocat/demo",
                url="https://github.com/octocat/demo",
                status="indexed",
                files_processed=1,
                total_chunks=1,
                embedded_chunks=1,
                skipped_unchanged=0,
                removed_stale=0,
                collection_name="repo_octocat__demo_12345678",
            ),
        ):
            resp = client.post(
                "/repositories/index",
                json={"url": "https://github.com/octocat/demo"},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["repo_id"] == "octocat/demo"
        assert body["files_processed"] == 1
        assert body["total_chunks"] == 1

        after = client.get("/repositories/octocat/demo/status")
        assert after.status_code == 200
        assert after.json()["cloned"] is True
    finally:
        app.dependency_overrides.clear()


def test_ask_endpoint_verified_citations_and_abstention(tmp_path: Path) -> None:
    """POST /ask serializes verified citations and abstention responses cleanly."""
    settings = _make_settings(tmp_path)
    repo_dir = settings.repositories_dir / "octocat__demo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    client = _client_with_settings(settings)

    try:
        missing = client.post(
            "/ask",
            json={"repo_id": "octocat/missing", "question": "Where is main?"},
        )
        assert missing.status_code == 404

        blank_q = client.post(
            "/ask",
            json={"repo_id": "octocat/demo", "question": "   "},
        )
        assert blank_q.status_code == 400

        verified_cit = Citation(
            repository="octocat/demo",
            file_path="app/main.py",
            start_line=1,
            end_line=2,
            snippet="def hello():\n    return 'hi'",
            source_tool="search_code",
            symbol_name="hello",
        )
        ok_response = AgentResponse(
            question="What does hello return?",
            repository_name="octocat/demo",
            final_answer="`hello` returns `'hi'`.",
            abstained=False,
            step_count=2,
            tool_call_count=1,
            tool_results=[],
            citations=[verified_cit],
            rejected_citations=[],
            citation_status="verified",
        )

        with patch("app.api.ask_repository_question", return_value=ok_response):
            ok = client.post(
                "/ask",
                json={"repo_id": "octocat/demo", "question": "What does hello return?"},
            )
        assert ok.status_code == 200
        data = ok.json()
        assert data["abstained"] is False
        assert data["citation_status"] == "verified"
        assert len(data["citations"]) == 1
        assert data["citations"][0]["file_path"] == "app/main.py"
        assert data["citations"][0]["start_line"] == 1

        abstain_response = AgentResponse(
            question="Where is GraphQL?",
            repository_name="octocat/demo",
            final_answer="ABSTAIN: Insufficient evidence in the repository.",
            abstained=True,
            step_count=2,
            tool_call_count=1,
            tool_results=[],
            citations=[],
            rejected_citations=[],
            citation_status="no_citations",
        )
        with patch("app.api.ask_repository_question", return_value=abstain_response):
            abstain = client.post(
                "/ask",
                json={"repo_id": "octocat/demo", "question": "Where is GraphQL?"},
            )
        assert abstain.status_code == 200
        ab_data = abstain.json()
        assert ab_data["abstained"] is True
        assert ab_data["citations"] == []
        assert "ABSTAIN:" in ab_data["answer"]
    finally:
        app.dependency_overrides.clear()


def test_concurrent_indexing_same_repo_serialized(tmp_path: Path) -> None:
    """Simultaneous indexing calls for the same repo_id are serialized by per-repo lock."""
    settings = _make_settings(tmp_path)
    repo_dir = settings.repositories_dir / "octocat__demo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "main.py").write_text("def a():\n    return 1\n", encoding="utf-8")

    active_calls = 0
    max_concurrent = 0

    def fake_index(repository, chunks, settings=None, embedder=None):
        nonlocal active_calls, max_concurrent
        active_calls += 1
        max_concurrent = max(max_concurrent, active_calls)
        time.sleep(0.05)
        active_calls -= 1
        return IndexStats(
            repository=repository,
            collection_name="repo_octocat__demo_1",
            total_chunks=len(chunks),
            embedded_chunks=len(chunks),
            skipped_unchanged=0,
            removed_stale=0,
        )

    with patch("app.service.index_repository", side_effect=fake_index):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                index_repository_from_url,
                "https://github.com/octocat/demo",
                settings,
            )
            f2 = pool.submit(
                index_repository_from_url,
                "https://github.com/octocat/demo",
                settings,
            )
            r1 = f1.result()
            r2 = f2.result()

    assert max_concurrent == 1
    assert r1.repo_id == "octocat/demo"
    assert r2.repo_id == "octocat/demo"
