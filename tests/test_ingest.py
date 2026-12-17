"""Tests for GitHub repository ingestion."""

from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

from app.config import Settings
from app.ingest import (
    CloneFailedError,
    CloneTimeoutError,
    InvalidRepositoryURLError,
    RepositoryAlreadyExistsError,
    RepositorySizeError,
    ingest_repository,
    parse_github_url,
)


def _make_settings(tmp_path: Path, max_size_mb: int = 100, timeout: int = 30) -> Settings:
    return Settings(
        repositories_dir=tmp_path / "repositories",
        max_repo_size_mb=max_size_mb,
        clone_timeout_seconds=timeout,
    )


def test_valid_github_url_parsing_and_ingestion(tmp_path: Path) -> None:
    """Valid public GitHub HTTPS URLs are parsed and shallow-cloned."""
    owner, repo, normalized = parse_github_url("https://github.com/octocat/Hello-World/")
    assert owner == "octocat"
    assert repo == "Hello-World"
    assert normalized == "https://github.com/octocat/Hello-World"

    settings = _make_settings(tmp_path)

    def fake_run(command, **kwargs):
        assert command[:5] == ["git", "clone", "--depth", "1", "--single-branch"]
        assert "--no-tags" in command
        assert kwargs["timeout"] == 30
        assert kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"
        target = Path(command[-1])
        target.mkdir(parents=True, exist_ok=True)
        (target / "README.md").write_text("# Hello World\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    with patch("app.ingest.subprocess.run", side_effect=fake_run):
        result = ingest_repository("https://github.com/octocat/Hello-World", settings=settings)

    assert result.owner == "octocat"
    assert result.repository == "Hello-World"
    assert result.url == "https://github.com/octocat/Hello-World"
    assert result.local_path == (tmp_path / "repositories" / "octocat__Hello-World").resolve()
    assert (result.local_path / "README.md").exists()
    assert result.size_bytes > 0


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "not-a-url",
        "http://github.com/octocat/Hello-World",
        "git@github.com:octocat/Hello-World.git",
        "https://github.com/octocat",
        "https://github.com/octocat/Hello-World/tree/main",
        "https://github.com/octocat/Hello-World.git",
        "https://github.com/octocat/Hello-World?tab=readme",
        "https://user:pass@github.com/octocat/Hello-World",
        "https://github.com/../etc",
        "https://github.com/-badowner/repo",
    ],
)
def test_invalid_url_rejected(bad_url: str, tmp_path: Path) -> None:
    """Malformed, non-HTTPS, credentialed, or traversal URLs are rejected."""
    settings = _make_settings(tmp_path)
    with pytest.raises(InvalidRepositoryURLError):
        ingest_repository(bad_url, settings=settings)


@pytest.mark.parametrize(
    "non_github_url",
    [
        "https://gitlab.com/owner/repo",
        "https://bitbucket.org/owner/repo",
        "https://github.com.evil.com/owner/repo",
        "https://example.com/owner/repo",
    ],
)
def test_non_github_url_rejected(non_github_url: str, tmp_path: Path) -> None:
    """Non-GitHub URLs are rejected."""
    settings = _make_settings(tmp_path)
    with pytest.raises(InvalidRepositoryURLError):
        ingest_repository(non_github_url, settings=settings)


def test_invalid_repository_clone_failure(tmp_path: Path) -> None:
    """Non-existent or inaccessible repositories raise CloneFailedError and leave no files."""
    settings = _make_settings(tmp_path)
    failed = subprocess.CompletedProcess(
        ["git", "clone"],
        128,
        stdout="",
        stderr="fatal: repository 'https://github.com/octocat/does-not-exist/' not found",
    )

    with patch("app.ingest.subprocess.run", return_value=failed):
        with pytest.raises(CloneFailedError, match="not found"):
            ingest_repository("https://github.com/octocat/does-not-exist", settings=settings)

    target = tmp_path / "repositories" / "octocat__does-not-exist"
    assert not target.exists()


def test_clone_timeout(tmp_path: Path) -> None:
    """Clone exceeding timeout raises CloneTimeoutError and cleans up staging files."""
    settings = _make_settings(tmp_path, timeout=5)

    with patch(
        "app.ingest.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["git", "clone"], timeout=5),
    ):
        with pytest.raises(CloneTimeoutError, match="timed out after 5 seconds"):
            ingest_repository("https://github.com/octocat/Hello-World", settings=settings)

    repos_dir = tmp_path / "repositories"
    assert list(repos_dir.iterdir()) == []


def test_existing_repository_not_overwritten(tmp_path: Path) -> None:
    """Existing repository directory is never overwritten."""
    settings = _make_settings(tmp_path)
    existing_dir = tmp_path / "repositories" / "octocat__Hello-World"
    existing_dir.mkdir(parents=True, exist_ok=True)
    marker = existing_dir / "keep.txt"
    marker.write_text("existing", encoding="utf-8")

    with patch("app.ingest.subprocess.run") as mock_run:
        with pytest.raises(RepositoryAlreadyExistsError):
            ingest_repository("https://github.com/octocat/Hello-World", settings=settings)
        mock_run.assert_not_called()

    assert marker.read_text(encoding="utf-8") == "existing"


def test_repository_size_limit_enforced(tmp_path: Path) -> None:
    """Cloned repository exceeding MAX_REPO_SIZE_MB is rejected and cleaned up."""
    settings = _make_settings(tmp_path, max_size_mb=1)

    def fake_large_clone(command, **kwargs):
        target = Path(command[-1])
        target.mkdir(parents=True, exist_ok=True)
        (target / "large.bin").write_bytes(b"x" * (1024 * 1024 + 10))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    with patch("app.ingest.subprocess.run", side_effect=fake_large_clone):
        with pytest.raises(RepositorySizeError, match="exceeding the 1 MB limit"):
            ingest_repository("https://github.com/octocat/Large-Repo", settings=settings)

    repos_dir = tmp_path / "repositories"
    assert list(repos_dir.iterdir()) == []
