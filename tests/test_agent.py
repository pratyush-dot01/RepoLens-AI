"""Tests for the LangGraph repository investigation agent and its two tools."""

import json
from pathlib import Path
from typing import Any, Sequence
from unittest.mock import patch

from langchain_core.messages import AIMessage
import pytest

from app.agent import SYSTEM_PROMPT, _create_default_llm, build_agent_graph, build_repository_tools, run_agent
from app.config import Settings
from app.index import SearchResult


class _FakeChatModel:
    """Mock LangChain chat model returning scripted AIMessage responses."""

    def __init__(self, responses: Sequence[AIMessage | Exception]) -> None:
        self._responses = list(responses)
        self.invocations = 0
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: Sequence[Any]) -> "_FakeChatModel":
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: Any) -> AIMessage:
        idx = min(self.invocations, len(self._responses) - 1)
        self.invocations += 1
        item = self._responses[idx]
        if isinstance(item, Exception):
            raise item
        return item


def _make_settings(tmp_path: Path, max_steps: int = 4) -> Settings:
    return Settings(
        repositories_dir=tmp_path / "repositories",
        max_repo_size_mb=100,
        clone_timeout_seconds=30,
        chroma_dir=tmp_path / "chroma",
        bm25_dir=tmp_path / "bm25",
        max_file_size_kb=64,
        max_agent_steps=max_steps,
        max_tool_calls=6,
        max_tool_output_chars=4000,
    )


def _create_repo(tmp_path: Path, repo_folder: str = "octocat__demo") -> Path:
    repo_dir = tmp_path / "repositories" / repo_folder
    (repo_dir / "app").mkdir(parents=True, exist_ok=True)
    (repo_dir / "app" / "auth.py").write_text(
        "def validate_user_token(token: str) -> bool:\n"
        "    if not token:\n"
        "        return False\n"
        "    return token.startswith('tok_')\n",
        encoding="utf-8",
    )
    return repo_dir


def test_agent_initialization_and_exactly_two_tools(tmp_path: Path) -> None:
    """Agent registers exactly search_code and read_file and compiles cleanly."""
    settings = _make_settings(tmp_path)
    llm = _FakeChatModel([AIMessage(content="ABSTAIN: Nothing asked.")])
    graph = build_agent_graph("octocat/demo", settings=settings, llm=llm)

    assert graph is not None
    assert [t.name for t in llm.bound_tools] == ["search_code", "read_file"]


def test_search_code_tool_and_empty_results(tmp_path: Path) -> None:
    """search_code delegates to retrieve_hybrid and handles empty results gracefully."""
    settings = _make_settings(tmp_path)
    tools = {t.name: t for t in build_repository_tools("octocat/demo", settings=settings)}
    search_tool = tools["search_code"]

    hit = SearchResult(
        chunk_id="octocat/demo:app/auth.py:function:validate_user_token:1-4:p1",
        text="def validate_user_token(token: str) -> bool:\n    return token.startswith('tok_')",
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

    with patch("app.agent.retrieve_hybrid", return_value=[hit]) as mock_ret:
        out = search_tool.invoke({"repository_name": "octocat/demo", "query": "token validation"})
        mock_ret.assert_called_once()
        assert "app/auth.py:1-4" in out
        assert "validate_user_token" in out

    with patch("app.agent.retrieve_hybrid", return_value=[]):
        empty_out = search_tool.invoke({"repository_name": "octocat/demo", "query": "nonexistent"})
        assert "No matching code" in empty_out


def test_read_file_tool_valid_invalid_missing_and_isolation(tmp_path: Path) -> None:
    """read_file returns numbered lines, blocks traversal/absolute paths, and enforces isolation."""
    _create_repo(tmp_path, "octocat__demo")
    _create_repo(tmp_path, "other__secret")
    settings = _make_settings(tmp_path)
    tools = {t.name: t for t in build_repository_tools("octocat/demo", settings=settings)}
    read_tool = tools["read_file"]
    search_tool = tools["search_code"]

    valid = read_tool.invoke(
        {"repository_name": "octocat/demo", "file_path": "app/auth.py", "start_line": 2, "end_line": 4}
    )
    assert "2:     if not token:" in valid
    assert "4:     return token.startswith('tok_')" in valid

    missing = read_tool.invoke({"repository_name": "octocat/demo", "file_path": "app/missing.py"})
    assert "File not found" in missing

    traversal = read_tool.invoke({"repository_name": "octocat/demo", "file_path": "../other__secret/app/auth.py"})
    assert "Invalid file path" in traversal

    absolute = read_tool.invoke({"repository_name": "octocat/demo", "file_path": "/etc/passwd"})
    assert "Invalid file path" in absolute

    bad_range = read_tool.invoke(
        {"repository_name": "octocat/demo", "file_path": "app/auth.py", "start_line": 5, "end_line": 2}
    )
    assert "Invalid line range" in bad_range

    # Repository isolation
    cross_read = read_tool.invoke({"repository_name": "other/secret", "file_path": "app/auth.py"})
    assert "Cross-repository access denied" in cross_read

    cross_search = search_tool.invoke({"repository_name": "other/secret", "query": "token"})
    assert "Cross-repository access denied" in cross_search


def test_agent_single_and_multi_step_tool_calling(tmp_path: Path) -> None:
    """Agent executes search_code then read_file across multiple steps before answering."""
    _create_repo(tmp_path, "octocat__demo")
    settings = _make_settings(tmp_path, max_steps=4)

    hit = SearchResult(
        chunk_id="id1",
        text="def validate_user_token(token: str) -> bool: ...",
        metadata={
            "file_path": "app/auth.py",
            "symbol_name": "validate_user_token",
            "symbol_type": "function",
            "start_line": 1,
            "end_line": 4,
        },
        score=3.0,
        source="rerank",
    )

    llm = _FakeChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_code",
                        "args": {"repository_name": "octocat/demo", "query": "token validation"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "read_file",
                        "args": {
                            "repository_name": "octocat/demo",
                            "file_path": "app/auth.py",
                            "start_line": 1,
                            "end_line": 4,
                        },
                    }
                ],
            ),
            AIMessage(
                content=json.dumps(
                    {
                        "answer": "`validate_user_token` in `app/auth.py` (lines 1-4) checks `token.startswith('tok_')`.",
                        "abstained": False,
                        "citations": [
                            {
                                "repository": "octocat/demo",
                                "file_path": "app/auth.py",
                                "start_line": 1,
                                "end_line": 4,
                                "snippet": (
                                    "def validate_user_token(token: str) -> bool:\n"
                                    "    if not token:\n"
                                    "        return False\n"
                                    "    return token.startswith('tok_')"
                                ),
                                "source_tool": "read_file",
                                "symbol_name": "validate_user_token",
                            }
                        ],
                    }
                )
            ),
        ]
    )

    with patch("app.agent.retrieve_hybrid", return_value=[hit]):
        resp = run_agent("octocat/demo", "How are user tokens validated?", settings=settings, llm=llm)

    assert resp.abstained is False
    assert resp.step_count == 3
    assert resp.tool_call_count == 2
    assert [r["tool"] for r in resp.tool_results] == ["search_code", "read_file"]
    assert "validate_user_token" in resp.final_answer


def test_agent_step_limit_enforcement(tmp_path: Path) -> None:
    """Agent stops at max_agent_steps even if LLM keeps requesting tool calls."""
    _create_repo(tmp_path, "octocat__demo")
    settings = _make_settings(tmp_path, max_steps=2)

    looping_tool_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_loop",
                "name": "search_code",
                "args": {"repository_name": "octocat/demo", "query": "loop"},
            }
        ],
    )
    llm = _FakeChatModel(
        [
            looping_tool_msg,
            AIMessage(content="Based on collected evidence, no further details were found."),
        ]
    )

    with patch("app.agent.retrieve_hybrid", return_value=[]):
        resp = run_agent("octocat/demo", "Keep searching", settings=settings, llm=llm)

    assert resp.step_count == 2
    assert resp.tool_call_count == 1
    assert resp.abstained is True
    assert "ABSTAIN:" in resp.final_answer


def test_agent_abstention_and_llm_failure_handling(tmp_path: Path) -> None:
    """Agent abstains when evidence is missing and handles LLM API errors gracefully."""
    settings = _make_settings(tmp_path, max_steps=4)

    abstain_llm = _FakeChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_code",
                        "args": {"repository_name": "octocat/demo", "query": "graphql"},
                    }
                ],
            ),
            AIMessage(content="ABSTAIN: Insufficient evidence in the repository for GraphQL."),
        ]
    )
    with patch("app.agent.retrieve_hybrid", return_value=[]):
        abstain_resp = run_agent("octocat/demo", "Where is GraphQL implemented?", settings=settings, llm=abstain_llm)

    assert abstain_resp.abstained is True
    assert "ABSTAIN:" in abstain_resp.final_answer

    failing_llm = _FakeChatModel([RuntimeError("OpenAI rate limit exceeded")])
    fail_resp = run_agent("octocat/demo", "Any question", settings=settings, llm=failing_llm)
    assert fail_resp.abstained is True
    assert "LLM error" in fail_resp.final_answer


def test_llm_provider_selection_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Provider selection supports openai and groq, rejects invalid providers, and checks keys."""
    base_kwargs = {
        "repositories_dir": tmp_path / "repositories",
        "max_repo_size_mb": 100,
        "clone_timeout_seconds": 30,
    }

    with patch("app.agent.ChatOpenAI") as mock_openai:
        s_openai = Settings(
            **base_kwargs,
            llm_provider="openai",
            openai_api_key="test-openai-key",
            llm_model="gpt-4o-mini",
        )
        assert "test-openai-key" not in repr(s_openai)
        _create_default_llm(s_openai)
        mock_openai.assert_called_once_with(
            model="gpt-4o-mini",
            api_key="test-openai-key",
            max_tokens=4096,
            temperature=0.0,
        )

    with patch("app.agent.ChatGroq") as mock_groq:
        s_groq = Settings(
            **base_kwargs,
            llm_provider="groq",
            groq_api_key="test-groq-key",
            llm_model="llama-3.3-70b-versatile",
        )
        assert "test-groq-key" not in repr(s_groq)
        _create_default_llm(s_groq)
        mock_groq.assert_called_once_with(
            model="llama-3.3-70b-versatile",
            api_key="test-groq-key",
            max_tokens=4096,
            temperature=0.0,
        )

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        _create_default_llm(Settings(**base_kwargs, llm_provider="openai", openai_api_key=None))

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        _create_default_llm(Settings(**base_kwargs, llm_provider="groq", groq_api_key=None))

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        Settings(**base_kwargs, llm_provider="invalid-provider")

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-env-groq")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    env_settings = Settings.from_env()
    assert env_settings.llm_provider == "groq"
    assert env_settings.llm_model == "llama-3.3-70b-versatile"
    assert "test-env-groq" not in repr(env_settings)


def test_system_prompt_contains_explicit_citation_rules() -> None:
    """SYSTEM_PROMPT explicitly instructs compact 1-6 line snippets and verbatim copying."""
    assert "read_file" in SYSTEM_PROMPT
    assert 'omit "138:"' in SYSTEM_PROMPT
    assert "1–6" in SYSTEM_PROMPT
    assert "smallest contiguous" in SYSTEM_PROMPT
    assert "under 150 words" in SYSTEM_PROMPT
    assert "start_line" in SYSTEM_PROMPT and "end_line" in SYSTEM_PROMPT
    assert "ellipses" in SYSTEM_PROMPT


def test_tool_free_synthesis_omits_tool_call_history(tmp_path: Path) -> None:
    """When step limit triggers tool-free synthesis, messages contain no ToolMessage or tool_calls."""
    _create_repo(tmp_path, "octocat__demo")
    settings = _make_settings(tmp_path, max_steps=2)

    recorded_calls: list[list[Any]] = []

    class _RecordingLLM:
        def __init__(self) -> None:
            self.i = 0

        def bind_tools(self, tools: Sequence[Any]) -> "_RecordingLLM":
            return self

        def invoke(self, messages: Any) -> AIMessage:
            recorded_calls.append(list(messages))
            self.i += 1
            if self.i == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "name": "search_code",
                            "args": {"repository_name": "octocat/demo", "query": "token"},
                        }
                    ],
                )
            if self.i == 2:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_2",
                            "name": "read_file",
                            "args": {"repository_name": "octocat/demo", "file_path": "app/auth.py"},
                        }
                    ],
                )
            return AIMessage(
                content=json.dumps(
                    {
                        "answer": "`validate_user_token` checks the `tok_` prefix.",
                        "abstained": False,
                        "citations": [
                            {
                                "repository": "octocat/demo",
                                "file_path": "app/auth.py",
                                "start_line": 1,
                                "end_line": 4,
                                "snippet": (
                                    "def validate_user_token(token: str) -> bool:\n"
                                    "    if not token:\n"
                                    "        return False\n"
                                    "    return token.startswith('tok_')"
                                ),
                                "source_tool": "search_code",
                                "symbol_name": "validate_user_token",
                            }
                        ],
                    }
                )
            )

    hit = SearchResult(
        chunk_id="id1",
        text="def validate_user_token(token: str) -> bool:\n    return token.startswith('tok_')",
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

    with patch("app.agent.retrieve_hybrid", return_value=[hit]):
        resp = run_agent("octocat/demo", "How are tokens validated?", settings=settings, llm=_RecordingLLM())

    assert resp.abstained is False
    assert resp.citation_status == "verified"
    assert len(recorded_calls) == 3
    synthesis_msgs = recorded_calls[2]
    assert len(synthesis_msgs) == 2
    assert synthesis_msgs[0].type == "system"
    assert "NO tools are available" in synthesis_msgs[0].content
    assert synthesis_msgs[1].type == "human"
    assert "app/auth.py:1-4" in synthesis_msgs[1].content
    assert not any(getattr(m, "tool_calls", None) for m in synthesis_msgs)
