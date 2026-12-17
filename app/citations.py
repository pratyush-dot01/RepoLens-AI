"""Structured citation extraction and source-grounded validation for RepoLens AI."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
from typing import Any, Sequence

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

ALLOWED_CITATION_EXTENSIONS = {".py", ".md"}
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```$", re.DOTALL)


@dataclass(frozen=True)
class Citation:
    """A structured reference to an exact line range in a repository source file."""

    repository: str
    file_path: str
    start_line: int
    end_line: int
    snippet: str
    source_tool: str = ""
    symbol_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize citation to a JSON-friendly dictionary."""
        return {
            "repository": self.repository,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "snippet": self.snippet,
            "source_tool": self.source_tool,
            "symbol_name": self.symbol_name,
        }


@dataclass(frozen=True)
class CitationValidationReport:
    """Result of validating candidate citations against repository source files."""

    valid_citations: list[Citation]
    rejected_citations: list[dict[str, Any]]
    status: str  # "verified" | "partial" | "none_valid" | "no_citations"


def _resolve_repo_root(repository_name: str, repositories_dir: Path) -> Path:
    """Resolve the local directory for a repository without trusting unsafe names."""
    if not repository_name or not repository_name.strip():
        raise ValueError("Repository name must be non-empty.")
    cleaned = repository_name.strip()
    if ".." in cleaned or "\\" in cleaned or cleaned.startswith("/"):
        raise ValueError(f"Unsafe repository name: {repository_name!r}.")
    folder_name = cleaned.replace("/", "__") if "/" in cleaned else cleaned
    base_dir = repositories_dir.resolve()
    candidate = (base_dir / folder_name).resolve()
    if candidate.parent != base_dir:
        raise ValueError(f"Repository path escapes storage root: {repository_name!r}.")
    if not candidate.is_dir():
        raise FileNotFoundError(f"Repository '{repository_name}' not found at {candidate}.")
    return candidate


def _normalize_snippet(text: str) -> str:
    """Normalize line endings and trailing line whitespace for exact snippet comparison."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    return "\n".join(line.rstrip() for line in lines).strip()


def extract_structured_response(
    raw_content: str,
    default_repository: str,
) -> tuple[str, list[Citation], bool]:
    """Parse JSON-structured agent output into (answer_text, candidate_citations, abstained).

    Falls back to plain text with no citations if the response is not valid JSON.
    Malformed citation entries are skipped cleanly.
    """
    text = (raw_content or "").strip()
    if not text:
        return "", [], True

    fence_match = _JSON_FENCE_RE.match(text)
    json_candidate = fence_match.group(1).strip() if fence_match else text

    try:
        payload = json.loads(json_candidate)
    except json.JSONDecodeError as exc:
        logger.warning(
            "Malformed or truncated structured JSON response (chars=%d): %s",
            len(text),
            exc,
        )
        return text, [], False

    if not isinstance(payload, dict):
        logger.warning(
            "Structured agent response JSON is not an object (type=%s).",
            type(payload).__name__,
        )
        return text, [], False

    answer = str(payload.get("answer") or "").strip()
    abstained = bool(payload.get("abstained", False))
    raw_citations = payload.get("citations")

    citations: list[Citation] = []
    if isinstance(raw_citations, list):
        for item in raw_citations:
            if not isinstance(item, dict):
                logger.warning("Skipping non-dict citation entry in structured response.")
                continue
            file_path = item.get("file_path")
            start_line = item.get("start_line")
            end_line = item.get("end_line")
            snippet = item.get("snippet")
            if (
                not isinstance(file_path, str)
                or isinstance(start_line, bool)
                or isinstance(end_line, bool)
                or not isinstance(start_line, int)
                or not isinstance(end_line, int)
                or not isinstance(snippet, str)
            ):
                logger.warning("Skipping malformed citation entry in structured response.")
                continue
            repo = item.get("repository")
            repo_name = repo.strip() if isinstance(repo, str) and repo.strip() else default_repository
            source_tool = str(item.get("source_tool") or "").strip()
            symbol_name = str(item.get("symbol_name") or "").strip()
            citations.append(
                Citation(
                    repository=repo_name,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    snippet=snippet,
                    source_tool=source_tool,
                    symbol_name=symbol_name,
                )
            )

    return answer, citations, abstained


def _evidence_observed_in_tools(
    file_path: str,
    tool_results: Sequence[dict[str, Any]] | None,
) -> bool:
    """Return True if file_path was returned by search_code or read_file in tool_results."""
    if tool_results is None:
        return True
    normalized = Path(file_path.strip()).as_posix()
    for entry in tool_results:
        tool_name = entry.get("tool")
        if tool_name not in {"search_code", "read_file"}:
            continue
        output = str(entry.get("output") or "")
        if normalized in output:
            return True
    return False


def validate_citations(
    repository_name: str,
    citations: Sequence[Citation],
    settings: Settings | None = None,
    tool_results: Sequence[dict[str, Any]] | None = None,
) -> CitationValidationReport:
    """Validate citations against actual repository files, line bounds, and source snippets.

    Note: Exact snippet verification establishes source authenticity, not that the
    source semantically supports every claim in the generated answer.
    """
    if not citations:
        return CitationValidationReport(
            valid_citations=[],
            rejected_citations=[],
            status="no_citations",
        )

    cfg = settings or get_settings()
    valid: list[Citation] = []
    rejected: list[dict[str, Any]] = []

    try:
        repo_root = _resolve_repo_root(repository_name, cfg.repositories_dir)
    except (ValueError, FileNotFoundError) as exc:
        for cit in citations:
            rejected.append({"citation": cit.to_dict(), "reason": str(exc)})
        return CitationValidationReport(
            valid_citations=[],
            rejected_citations=rejected,
            status="none_valid",
        )

    for cit in citations:
        reason = _validate_single_citation(
            active_repository=repository_name,
            repo_root=repo_root,
            citation=cit,
            max_file_size_kb=cfg.max_file_size_kb,
            tool_results=tool_results,
        )
        if reason is None:
            valid.append(cit)
        else:
            rejected.append({"citation": cit.to_dict(), "reason": reason})

    if valid and not rejected:
        status = "verified"
    elif valid and rejected:
        status = "partial"
    else:
        status = "none_valid"

    return CitationValidationReport(
        valid_citations=valid,
        rejected_citations=rejected,
        status=status,
    )


def _validate_single_citation(
    active_repository: str,
    repo_root: Path,
    citation: Citation,
    max_file_size_kb: int,
    tool_results: Sequence[dict[str, Any]] | None,
) -> str | None:
    """Validate one Citation, returning an error reason string or None if valid."""
    if citation.repository.strip() != active_repository.strip():
        return (
            f"Citation repository {citation.repository!r} does not match "
            f"active repository {active_repository!r}."
        )

    raw_path = citation.file_path.strip()
    if not raw_path:
        return "Empty file_path."
    if raw_path.startswith(("/", "\\")) or ":" in raw_path or ".." in Path(raw_path).parts:
        return f"Invalid or unsafe file_path: {citation.file_path!r}."

    rel_path = Path(raw_path)
    if rel_path.is_absolute():
        return f"Absolute file_path is not allowed: {citation.file_path!r}."

    target_file = (repo_root / rel_path).resolve()
    try:
        target_file.relative_to(repo_root)
    except ValueError:
        return f"Path escapes repository root: {citation.file_path!r}."

    if target_file.is_symlink() or not target_file.is_file():
        return f"File does not exist in repository: {citation.file_path!r}."

    if target_file.suffix.lower() not in ALLOWED_CITATION_EXTENSIONS:
        return f"Unsupported file extension for citation: {target_file.suffix!r}."

    if (
        isinstance(citation.start_line, bool)
        or isinstance(citation.end_line, bool)
        or not isinstance(citation.start_line, int)
        or not isinstance(citation.end_line, int)
    ):
        return "Line numbers must be integers."

    if citation.start_line < 1 or citation.end_line < citation.start_line:
        return f"Invalid line range {citation.start_line}-{citation.end_line}."

    max_bytes = max_file_size_kb * 1024
    try:
        if target_file.stat().st_size > max_bytes:
            return f"File exceeds {max_file_size_kb} KB limit."
        raw_bytes = target_file.read_bytes()
    except OSError as exc:
        return f"Unable to read file: {exc}"

    if b"\x00" in raw_bytes[:8192]:
        return "Binary file cannot be cited."

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "File is not valid UTF-8."

    lines = text.splitlines()
    if citation.end_line > len(lines):
        return (
            f"Line range {citation.start_line}-{citation.end_line} exceeds "
            f"file length ({len(lines)} lines)."
        )

    if not _evidence_observed_in_tools(rel_path.as_posix(), tool_results):
        return f"Cited file {rel_path.as_posix()!r} was not observed in tool evidence."

    cited_norm = _normalize_snippet(citation.snippet)
    if not cited_norm:
        return "Citation snippet is empty."

    actual_slice = "\n".join(lines[citation.start_line - 1 : citation.end_line])
    actual_norm = _normalize_snippet(actual_slice)
    if cited_norm != actual_norm:
        return "Cited snippet does not match the actual source lines."

    if citation.symbol_name and citation.symbol_name.strip():
        if citation.symbol_name.strip() not in actual_slice:
            return f"Cited symbol {citation.symbol_name!r} not found in cited lines."

    return None
