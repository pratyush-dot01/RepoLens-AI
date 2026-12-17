"""GitHub repository ingestion module for RepoLens AI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time
from urllib.parse import urlparse

from app.config import Settings, get_settings

_OWNER_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
_REPO_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,100}$")


class IngestionError(Exception):
    """Base exception for repository ingestion failures."""


class InvalidRepositoryURLError(IngestionError):
    """Raised when a URL is not a valid public GitHub HTTPS repository URL."""


class RepositoryAlreadyExistsError(IngestionError):
    """Raised when the target repository directory already exists."""


class RepositorySizeError(IngestionError):
    """Raised when a cloned repository exceeds the configured size limit."""


class CloneTimeoutError(IngestionError):
    """Raised when git clone exceeds the configured timeout."""


class CloneFailedError(IngestionError):
    """Raised when git clone fails due to an invalid repo or network error."""


@dataclass(frozen=True)
class IngestionResult:
    """Metadata returned after a successful repository ingestion."""

    owner: str
    repository: str
    url: str
    local_path: Path
    size_bytes: int


def parse_github_url(url: str) -> tuple[str, str, str]:
    """Validate and parse a public GitHub HTTPS repository URL.

    Returns a tuple of (owner, repository, normalized_url).
    """
    if not isinstance(url, str) or not url.strip():
        raise InvalidRepositoryURLError("Repository URL must be a non-empty string.")

    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)

    if parsed.scheme != "https":
        raise InvalidRepositoryURLError(
            "Only HTTPS GitHub repository URLs are supported (e.g. https://github.com/owner/repository)."
        )

    if parsed.username or parsed.password:
        raise InvalidRepositoryURLError("Repository URL must not contain credentials.")

    if parsed.netloc.lower() != "github.com":
        raise InvalidRepositoryURLError(
            "Only github.com URLs are supported (e.g. https://github.com/owner/repository)."
        )

    if parsed.query or parsed.fragment or parsed.params:
        raise InvalidRepositoryURLError("Repository URL must not contain query parameters or fragments.")

    segments = [seg for seg in parsed.path.split("/") if seg]
    if len(segments) != 2:
        raise InvalidRepositoryURLError(
            "Repository URL must follow the format https://github.com/owner/repository."
        )

    owner, repo = segments
    if not _OWNER_PATTERN.match(owner):
        raise InvalidRepositoryURLError(f"Invalid GitHub owner name: {owner!r}.")

    if repo in {".", ".."} or repo.endswith(".git") or not _REPO_PATTERN.match(repo):
        raise InvalidRepositoryURLError(
            f"Invalid GitHub repository name: {repo!r}. Expected format https://github.com/owner/repository."
        )

    normalized_url = f"https://github.com/{owner}/{repo}"
    return owner, repo, normalized_url


def _resolve_target_dir(repositories_dir: Path, owner: str, repo: str) -> Path:
    """Compute and validate the target directory inside repositories_dir."""
    base_dir = repositories_dir.resolve()
    target_dir = (base_dir / f"{owner}__{repo}").resolve()
    if target_dir.parent != base_dir:
        raise InvalidRepositoryURLError("Unsafe repository path detected.")
    return target_dir


def _handle_remove_readonly(func, path, exc_info):  # pragma: no cover - platform specific
    """Clear read-only attribute on Windows files (e.g., .git objects) before deletion."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _remove_tree(path: Path) -> None:
    """Safely remove a directory tree, handling read-only git files on Windows."""
    if not path.exists():
        return

    for attempt in range(5):
        try:
            if sys.version_info >= (3, 12):
                shutil.rmtree(
                    path,
                    onexc=lambda func, p, _exc: _handle_remove_readonly(func, p, None),
                )
            else:
                shutil.rmtree(path, onerror=_handle_remove_readonly)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2)


def _get_directory_size_bytes(path: Path) -> int:
    """Return total size in bytes of regular files inside path."""
    total = 0
    for root, _, files in os.walk(path):
        for filename in files:
            file_path = Path(root) / filename
            if not file_path.is_symlink():
                total += file_path.stat().st_size
    return total


def ingest_repository(url: str, settings: Settings | None = None) -> IngestionResult:
    """Shallow-clone a public GitHub repository into the local repositories directory."""
    cfg = settings or get_settings()
    owner, repo, normalized_url = parse_github_url(url)

    base_dir = cfg.repositories_dir.resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    target_dir = _resolve_target_dir(base_dir, owner, repo)
    if target_dir.exists():
        raise RepositoryAlreadyExistsError(
            f"Repository '{owner}/{repo}' already exists at {target_dir}."
        )

    max_bytes = cfg.max_repo_size_mb * 1024 * 1024

    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"

    command = [
        "git",
        "clone",
        "--depth",
        "1",
        "--single-branch",
        "--no-tags",
        normalized_url,
        str(target_dir),
    ]

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=cfg.clone_timeout_seconds,
            env=env,
            check=False,
        )
    except FileNotFoundError as exc:
        _remove_tree(target_dir)
        raise IngestionError("git executable not found in PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        _remove_tree(target_dir)
        raise CloneTimeoutError(
            f"Cloning '{normalized_url}' timed out after {cfg.clone_timeout_seconds} seconds."
        ) from exc

    if completed.returncode != 0:
        _remove_tree(target_dir)
        stderr = (completed.stderr or "").strip()
        raise CloneFailedError(
            f"Failed to clone '{normalized_url}': {stderr or f'git exited with code {completed.returncode}'}"
        )

    size_bytes = _get_directory_size_bytes(target_dir)
    if size_bytes > max_bytes:
        _remove_tree(target_dir)
        size_mb = size_bytes / (1024 * 1024)
        raise RepositorySizeError(
            f"Repository '{owner}/{repo}' is {size_mb:.2f} MB, exceeding the {cfg.max_repo_size_mb} MB limit."
        )

    return IngestionResult(
        owner=owner,
        repository=repo,
        url=normalized_url,
        local_path=target_dir,
        size_bytes=size_bytes,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for repository ingestion."""
    parser = argparse.ArgumentParser(
        description="Ingest a public GitHub repository via shallow clone."
    )
    parser.add_argument("url", help="Public GitHub URL (https://github.com/owner/repository)")
    args = parser.parse_args(argv)

    try:
        result = ingest_repository(args.url)
    except IngestionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    size_mb = result.size_bytes / (1024 * 1024)
    print(
        f"Ingested {result.owner}/{result.repository} into {result.local_path} ({size_mb:.2f} MB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
