"""AST-based Python and heading-based Markdown parser for RepoLens AI."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import logging
from pathlib import Path
import re

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".py", ".md"}

IGNORED_DIRS = {
    ".git",
    "venv",
    ".venv",
    "env",
    "node_modules",
    "__pycache__",
    "tests",
    "test",
    "__tests__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
}

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+#+\s*)?$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


@dataclass(frozen=True)
class ParsedElement:
    """A semantic unit extracted from a Python or Markdown source file."""

    repository: str
    file_path: str
    start_line: int
    end_line: int
    symbol_name: str
    symbol_type: str
    parent_class: str | None
    language: str
    source_code: str
    heading_hierarchy: tuple[str, ...] = ()


def _is_ignored_dir(dir_name: str) -> bool:
    """Return True if a directory name should be skipped during repository traversal."""
    return dir_name in IGNORED_DIRS or dir_name.endswith(".egg-info")


def _is_ignored_file(path: Path) -> bool:
    """Return True if a file should be skipped based on extension, test naming, or generated pattern."""
    name = path.name
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return True
    if suffix == ".py":
        if name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
            return True
        if name.endswith("_pb2.py") or name.endswith("_pb2_grpc.py"):
            return True
    return False


def _read_text_file(path: Path, max_file_size_bytes: int) -> str | None:
    """Read a UTF-8 text file if it is within size limits and not binary."""
    try:
        size = path.stat().st_size
    except OSError:
        return None

    if size == 0 or size > max_file_size_bytes:
        return None

    try:
        raw = path.read_bytes()
    except OSError:
        return None

    if b"\x00" in raw[:8192]:
        return None

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def discover_files(repo_path: Path, max_file_size_bytes: int) -> list[tuple[Path, str]]:
    """Discover eligible .py and .md files in repo_path without duplicates.

    Returns a sorted list of (absolute_path, relative_posix_path).
    """
    root = repo_path.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Repository directory does not exist: {root}")

    discovered: list[tuple[Path, str]] = []
    seen_paths: set[Path] = set()

    def _walk(current_dir: Path) -> None:
        try:
            entries = sorted(current_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            return

        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if not _is_ignored_dir(entry.name):
                    _walk(entry)
                continue
            if not entry.is_file() or _is_ignored_file(entry):
                continue

            resolved = entry.resolve()
            if resolved in seen_paths:
                continue
            try:
                if resolved.stat().st_size > max_file_size_bytes:
                    continue
            except OSError:
                continue

            seen_paths.add(resolved)
            rel_path = entry.relative_to(root).as_posix()
            discovered.append((resolved, rel_path))

    _walk(root)
    return discovered


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    """Return the exact source slice for 1-indexed inclusive line bounds."""
    return "\n".join(lines[start_line - 1 : end_line])


def _node_start_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    """Return the earliest line number of a definition, including decorators."""
    if node.decorator_list:
        return min(d.lineno for d in node.decorator_list)
    return node.lineno


def parse_python_source(
    source_text: str,
    repository: str,
    file_path: str,
) -> list[ParsedElement]:
    """Parse Python source text into module docs, functions, classes, and methods."""
    try:
        tree = ast.parse(source_text, filename=file_path)
    except SyntaxError as exc:
        logger.warning("Skipping Python file with syntax error %s: %s", file_path, exc)
        return []

    lines = source_text.splitlines()
    if not lines:
        return []

    elements: list[ParsedElement] = []

    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        doc_node = tree.body[0]
        doc_start = doc_node.lineno
        doc_end = doc_node.end_lineno or doc_start
        elements.append(
            ParsedElement(
                repository=repository,
                file_path=file_path,
                start_line=doc_start,
                end_line=doc_end,
                symbol_name=Path(file_path).stem,
                symbol_type="module",
                parent_class=None,
                language="python",
                source_code=_slice_lines(lines, doc_start, doc_end),
            )
        )

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start_line = _node_start_line(node)
            end_line = node.end_lineno or node.lineno
            elements.append(
                ParsedElement(
                    repository=repository,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    symbol_name=node.name,
                    symbol_type="function",
                    parent_class=None,
                    language="python",
                    source_code=_slice_lines(lines, start_line, end_line),
                )
            )
        elif isinstance(node, ast.ClassDef):
            class_start = _node_start_line(node)
            class_end = node.end_lineno or node.lineno
            methods = [
                item
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]

            if methods:
                first_method_start = _node_start_line(methods[0])
                header_end = max(class_start, first_method_start - 1)
            else:
                header_end = class_end

            elements.append(
                ParsedElement(
                    repository=repository,
                    file_path=file_path,
                    start_line=class_start,
                    end_line=header_end,
                    symbol_name=node.name,
                    symbol_type="class",
                    parent_class=None,
                    language="python",
                    source_code=_slice_lines(lines, class_start, header_end),
                )
            )

            for method in methods:
                method_start = _node_start_line(method)
                method_end = method.end_lineno or method.lineno
                elements.append(
                    ParsedElement(
                        repository=repository,
                        file_path=file_path,
                        start_line=method_start,
                        end_line=method_end,
                        symbol_name=method.name,
                        symbol_type="method",
                        parent_class=node.name,
                        language="python",
                        source_code=_slice_lines(lines, method_start, method_end),
                    )
                )

    return elements


def parse_markdown_source(
    source_text: str,
    repository: str,
    file_path: str,
) -> list[ParsedElement]:
    """Split a Markdown document into heading-based sections, preserving hierarchy."""
    lines = source_text.splitlines()
    if not lines or not source_text.strip():
        return []

    elements: list[ParsedElement] = []
    heading_stack: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    current_start = 1
    current_title = Path(file_path).name
    current_type = "markdown"
    current_hierarchy: tuple[str, ...] = ()
    saw_heading = False

    for idx, line in enumerate(lines, start=1):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            continue

        if in_fence:
            continue

        heading_match = _ATX_HEADING_RE.match(line)
        if not heading_match:
            continue

        if idx > current_start:
            section_text = _slice_lines(lines, current_start, idx - 1)
            if section_text.strip():
                elements.append(
                    ParsedElement(
                        repository=repository,
                        file_path=file_path,
                        start_line=current_start,
                        end_line=idx - 1,
                        symbol_name=current_title,
                        symbol_type=current_type,
                        parent_class=None,
                        language="markdown",
                        source_code=section_text,
                        heading_hierarchy=current_hierarchy,
                    )
                )

        level = len(heading_match.group(1))
        title = heading_match.group(2).strip()
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title))

        saw_heading = True
        current_start = idx
        current_title = title
        current_type = "section"
        current_hierarchy = tuple(t for _, t in heading_stack)

    if current_start <= len(lines):
        final_text = _slice_lines(lines, current_start, len(lines))
        if final_text.strip():
            elements.append(
                ParsedElement(
                    repository=repository,
                    file_path=file_path,
                    start_line=current_start,
                    end_line=len(lines),
                    symbol_name=current_title if saw_heading else Path(file_path).name,
                    symbol_type=current_type if saw_heading else "markdown",
                    parent_class=None,
                    language="markdown",
                    source_code=final_text,
                    heading_hierarchy=current_hierarchy if saw_heading else (),
                )
            )

    return elements


def parse_repository(
    repo_path: Path,
    repository_name: str | None = None,
    settings: Settings | None = None,
) -> list[ParsedElement]:
    """Parse all eligible Python and Markdown files in a cloned repository."""
    cfg = settings or get_settings()
    repo_root = repo_path.resolve()
    repo_name = repository_name or repo_root.name
    max_file_size_bytes = cfg.max_file_size_kb * 1024

    elements: list[ParsedElement] = []
    for abs_path, rel_path in discover_files(repo_root, max_file_size_bytes):
        text = _read_text_file(abs_path, max_file_size_bytes)
        if text is None:
            continue

        if abs_path.suffix.lower() == ".py":
            elements.extend(parse_python_source(text, repo_name, rel_path))
        elif abs_path.suffix.lower() == ".md":
            elements.extend(parse_markdown_source(text, repo_name, rel_path))

    return elements
