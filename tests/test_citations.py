"""Tests for structured citation extraction, validation, and agent integration."""

import json
import logging
from pathlib import Path
from typing import Any, Sequence
from unittest.mock import patch

from langchain_core.messages import AIMessage

from app.agent import run_agent
from app.citations import (
    Citation,
    extract_structured_response,
    validate_citations,
)
from app.config import Settings
from app.index import SearchResult


class _FakeChatModel:
    def __init__(self, responses: Sequence[AIMessage]) -> None:
        self._responses = list(responses)
        self.invocations = 0

    def bind_tools(self, tools: Sequence[Any]) -> "_FakeChatModel":
        return self

    def invoke(self, messages: Any) -> AIMessage:
        idx = min(self.invocations, len(self._responses) - 1)
        self.invocations += 1
        return self._responses[idx]


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        repositories_dir=tmp_path / "repositories",
        max_repo_size_mb=100,
        clone_timeout_seconds=30,
        chroma_dir=tmp_path / "chroma",
        bm25_dir=tmp_path / "bm25",
        max_file_size_kb=64,
    )


def _setup_sample_repo(tmp_path: Path, folder: str = "octocat__demo") -> Path:
    repo = tmp_path / "repositories" / folder
    (repo / "app").mkdir(parents=True, exist_ok=True)
    (repo / "app" / "auth.py").write_text(
        "def validate_user_token(token: str) -> bool:\n"
        "    if not token:\n"
        "        return False\n"
        "    return token.startswith('tok_')\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text(
        "# Demo Repo\n\nAuthentication helpers.\n",
        encoding="utf-8",
    )
    return repo


def test_valid_and_multiple_citations(tmp_path: Path) -> None:
    """Valid Python and Markdown citations pass verification with status='verified'."""
    _setup_sample_repo(tmp_path)
    settings = _make_settings(tmp_path)

    citations = [
        Citation(
            repository="octocat/demo",
            file_path="app/auth.py",
            start_line=1,
            end_line=4,
            snippet=(
                "def validate_user_token(token: str) -> bool:\n"
                "    if not token:\n"
                "        return False\n"
                "    return token.startswith('tok_')"
            ),
            source_tool="read_file",
            symbol_name="validate_user_token",
        ),
        Citation(
            repository="octocat/demo",
            file_path="README.md",
            start_line=1,
            end_line=3,
            snippet="# Demo Repo\n\nAuthentication helpers.",
            source_tool="search_code",
        ),
    ]
    report = validate_citations("octocat/demo", citations, settings=settings)
    assert report.status == "verified"
    assert len(report.valid_citations) == 2
    assert report.rejected_citations == []


def test_empty_citations_and_invalid_repository(tmp_path: Path) -> None:
    """Empty citations return no_citations; missing/unsafe repository rejects all citations."""
    settings = _make_settings(tmp_path)
    empty_report = validate_citations("octocat/demo", [], settings=settings)
    assert empty_report.status == "no_citations"
    assert empty_report.valid_citations == []

    cit = Citation(
        repository="missing/repo",
        file_path="app/auth.py",
        start_line=1,
        end_line=1,
        snippet="x = 1",
    )
    missing_report = validate_citations("missing/repo", [cit], settings=settings)
    assert missing_report.status == "none_valid"
    assert missing_report.valid_citations == []
    assert len(missing_report.rejected_citations) == 1

    unsafe_report = validate_citations("../outside", [cit], settings=settings)
    assert unsafe_report.status == "none_valid"


def test_citation_rejection_cases(tmp_path: Path) -> None:
    """Missing files, traversal, bad line bounds, mismatched snippets, and cross-repo citations are rejected."""
    _setup_sample_repo(tmp_path, "octocat__demo")
    _setup_sample_repo(tmp_path, "other__repo")
    settings = _make_settings(tmp_path)

    bad_cases = [
        # Missing file
        Citation("octocat/demo", "app/nope.py", 1, 1, "x = 1"),
        # Path traversal
        Citation("octocat/demo", "../other__repo/app/auth.py", 1, 1, "def validate_user_token(token: str) -> bool:"),
        # Invalid start line
        Citation("octocat/demo", "app/auth.py", 0, 2, "def validate_user_token(token: str) -> bool:"),
        # Invalid end line (< start_line)
        Citation("octocat/demo", "app/auth.py", 3, 2, "return False"),
        # Line range beyond EOF
        Citation("octocat/demo", "app/auth.py", 1, 99, "def validate_user_token(token: str) -> bool:"),
        # Incorrect snippet
        Citation("octocat/demo", "app/auth.py", 1, 2, "def fabricated_function():\n    pass"),
        # Fabricated symbol name not in lines
        Citation(
            "octocat/demo",
            "app/auth.py",
            1,
            2,
            "def validate_user_token(token: str) -> bool:\n    if not token:",
            symbol_name="non_existent_symbol",
        ),
        # Citation from another repository
        Citation("other/repo", "app/auth.py", 1, 1, "def validate_user_token(token: str) -> bool:"),
    ]

    report = validate_citations("octocat/demo", bad_cases, settings=settings)
    assert report.status == "none_valid"
    assert report.valid_citations == []
    assert len(report.rejected_citations) == len(bad_cases)


def test_extract_structured_response_handles_fences_and_malformed_items() -> None:
    """extract_structured_response parses fenced JSON and drops malformed citation entries."""
    raw = (
        "```json\n"
        + json.dumps(
            {
                "answer": "Verified answer.",
                "abstained": False,
                "citations": [
                    {
                        "file_path": "app/auth.py",
                        "start_line": 1,
                        "end_line": 2,
                        "snippet": "code",
                    },
                    {"file_path": "bad.py", "start_line": "one", "end_line": 2, "snippet": "x"},
                ],
            }
        )
        + "\n```"
    )
    answer, citations, abstained = extract_structured_response(raw, "octocat/demo")
    assert answer == "Verified answer."
    assert abstained is False
    assert len(citations) == 1
    assert citations[0].repository == "octocat/demo"


def test_agent_with_valid_and_invalid_citations(tmp_path: Path) -> None:
    """Agent keeps verified citations and abstains when all citations are fabricated."""
    _setup_sample_repo(tmp_path)
    settings = _make_settings(tmp_path)

    hit = SearchResult(
        chunk_id="id1",
        text="def validate_user_token(token: str) -> bool:\n    if not token:\n        return False\n    return token.startswith('tok_')",
        metadata={
            "file_path": "app/auth.py",
            "symbol_name": "validate_user_token",
            "symbol_type": "function",
            "start_line": 1,
            "end_line": 4,
        },
        score=2.5,
        source="rerank",
    )

    valid_json = json.dumps(
        {
            "answer": "`validate_user_token` checks `token.startswith('tok_')`.",
            "abstained": False,
            "citations": [
                {
                    "repository": "octocat/demo",
                    "file_path": "app/auth.py",
                    "start_line": 1,
                    "end_line": 4,
                    "snippet": hit.text,
                    "source_tool": "search_code",
                    "symbol_name": "validate_user_token",
                }
            ],
        }
    )
    llm_ok = _FakeChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "search_code",
                        "args": {"repository_name": "octocat/demo", "query": "validate_user_token"},
                    }
                ],
            ),
            AIMessage(content=valid_json),
        ]
    )

    with patch("app.agent.retrieve_hybrid", return_value=[hit]):
        resp_ok = run_agent("octocat/demo", "How are tokens validated?", settings=settings, llm=llm_ok)

    assert resp_ok.abstained is False
    assert resp_ok.citation_status == "verified"
    assert len(resp_ok.citations) == 1
    assert resp_ok.citations[0].file_path == "app/auth.py"
    assert resp_ok.to_dict()["citation_status"] == "verified"

    fabricated_json = json.dumps(
        {
            "answer": "It uses check_magic_cookie.",
            "abstained": False,
            "citations": [
                {
                    "repository": "octocat/demo",
                    "file_path": "app/auth.py",
                    "start_line": 1,
                    "end_line": 2,
                    "snippet": "def check_magic_cookie():\n    return True",
                    "source_tool": "search_code",
                }
            ],
        }
    )
    llm_bad = _FakeChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "search_code",
                        "args": {"repository_name": "octocat/demo", "query": "cookie"},
                    }
                ],
            ),
            AIMessage(content=fabricated_json),
        ]
    )

    with patch("app.agent.retrieve_hybrid", return_value=[hit]):
        resp_bad = run_agent("octocat/demo", "How do cookies work?", settings=settings, llm=llm_bad)

    assert resp_bad.abstained is True
    assert resp_bad.citations == []
    assert resp_bad.citation_status == "none_valid"
    assert len(resp_bad.rejected_citations) == 1
    assert "ABSTAIN:" in resp_bad.final_answer


def test_truncated_json_response_is_logged_and_abstains(tmp_path: Path, caplog) -> None:
    """Truncated JSON responses log a clear warning and trigger safe abstention."""
    _setup_sample_repo(tmp_path)
    settings = _make_settings(tmp_path)

    truncated = '{"answer": "Partial answer", "abstained": false, "citations": [{"file_path": "app/auth.py", "snippet": "def'
    with caplog.at_level(logging.WARNING):
        answer, citations, abstained = extract_structured_response(truncated, "octocat/demo")
    assert citations == []
    assert abstained is False
    assert answer == truncated
    assert "Malformed or truncated structured JSON response" in caplog.text

    caplog.clear()
    llm_trunc = _FakeChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "search_code",
                        "args": {"repository_name": "octocat/demo", "query": "validate_user_token"},
                    }
                ],
            ),
            AIMessage(content=truncated),
        ]
    )
    hit = SearchResult(
        chunk_id="id1",
        text="def validate_user_token(token: str) -> bool:\n    return True",
        metadata={
            "file_path": "app/auth.py",
            "symbol_name": "validate_user_token",
            "symbol_type": "function",
            "start_line": 1,
            "end_line": 4,
        },
        score=2.5,
        source="rerank",
    )
    with caplog.at_level(logging.WARNING):
        with patch("app.agent.retrieve_hybrid", return_value=[hit]):
            resp = run_agent("octocat/demo", "How are tokens validated?", settings=settings, llm=llm_trunc)

    assert resp.abstained is True
    assert resp.citation_status == "no_citations"
    assert "Malformed or truncated structured JSON response" in caplog.text
    assert "Abstaining due to missing/unverified citations" in caplog.text
