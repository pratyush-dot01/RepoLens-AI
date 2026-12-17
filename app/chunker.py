"""Semantic chunking and metadata structures for RepoLens AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from app.config import Settings, get_settings
from app.parser import ParsedElement, parse_repository


@dataclass(frozen=True)
class ChunkMetadata:
    """Structured metadata associated with a single code or documentation chunk."""

    chunk_id: str
    repository: str
    file_path: str
    language: str
    symbol_name: str
    symbol_type: str
    start_line: int
    end_line: int
    parent_class: str | None = None
    heading_hierarchy: tuple[str, ...] = ()
    part_index: int = 1
    total_parts: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata into flat primitive values for ChromaDB and BM25."""
        return {
            "chunk_id": self.chunk_id,
            "repository": self.repository,
            "file_path": self.file_path,
            "language": self.language,
            "symbol_name": self.symbol_name,
            "symbol_type": self.symbol_type,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "parent_class": self.parent_class or "",
            "heading_hierarchy": " > ".join(self.heading_hierarchy),
            "part_index": self.part_index,
            "total_parts": self.total_parts,
        }


@dataclass(frozen=True)
class Chunk:
    """A self-contained semantic chunk with separate text and metadata."""

    id: str
    text: str
    metadata: ChunkMetadata


def _build_chunk_id(element: ParsedElement, start_line: int, end_line: int, part_index: int) -> str:
    """Create a deterministic, collision-free chunk identifier."""
    owner_prefix = f"{element.parent_class}." if element.parent_class else ""
    return (
        f"{element.repository}:{element.file_path}:"
        f"{element.symbol_type}:{owner_prefix}{element.symbol_name}:"
        f"{start_line}-{end_line}:p{part_index}"
    )


def _split_lines_with_bounds(
    source_code: str,
    base_start_line: int,
    max_chunk_chars: int,
    max_chunk_lines: int,
) -> list[tuple[int, int, str]]:
    """Split oversized text along line boundaries while preserving exact line numbers."""
    lines = source_code.splitlines()
    if not lines:
        return []

    parts: list[tuple[int, int, str]] = []
    current_lines: list[str] = []
    current_chars = 0
    current_start = base_start_line

    for offset, line in enumerate(lines):
        line_no = base_start_line + offset
        added_chars = len(line) + (1 if current_lines else 0)

        exceeds_chars = current_lines and (current_chars + added_chars > max_chunk_chars)
        exceeds_lines = len(current_lines) >= max_chunk_lines

        if exceeds_chars or exceeds_lines:
            parts.append((current_start, line_no - 1, "\n".join(current_lines)))
            current_lines = [line]
            current_chars = len(line)
            current_start = line_no
        else:
            current_lines.append(line)
            current_chars += added_chars

    if current_lines:
        last_line = base_start_line + len(lines) - 1
        parts.append((current_start, last_line, "\n".join(current_lines)))

    return parts


def chunk_element(
    element: ParsedElement,
    max_chunk_chars: int = 4000,
    max_chunk_lines: int = 150,
) -> list[Chunk]:
    """Convert a ParsedElement into one or more semantic Chunks."""
    if not element.source_code.strip():
        return []

    line_count = len(element.source_code.splitlines())
    if len(element.source_code) <= max_chunk_chars and line_count <= max_chunk_lines:
        chunk_id = _build_chunk_id(element, element.start_line, element.end_line, 1)
        metadata = ChunkMetadata(
            chunk_id=chunk_id,
            repository=element.repository,
            file_path=element.file_path,
            language=element.language,
            symbol_name=element.symbol_name,
            symbol_type=element.symbol_type,
            start_line=element.start_line,
            end_line=element.end_line,
            parent_class=element.parent_class,
            heading_hierarchy=element.heading_hierarchy,
            part_index=1,
            total_parts=1,
        )
        return [Chunk(id=chunk_id, text=element.source_code, metadata=metadata)]

    parts = _split_lines_with_bounds(
        element.source_code,
        element.start_line,
        max_chunk_chars=max_chunk_chars,
        max_chunk_lines=max_chunk_lines,
    )
    total_parts = len(parts)
    chunks: list[Chunk] = []
    for idx, (start_line, end_line, text) in enumerate(parts, start=1):
        chunk_id = _build_chunk_id(element, start_line, end_line, idx)
        metadata = ChunkMetadata(
            chunk_id=chunk_id,
            repository=element.repository,
            file_path=element.file_path,
            language=element.language,
            symbol_name=element.symbol_name,
            symbol_type=element.symbol_type,
            start_line=start_line,
            end_line=end_line,
            parent_class=element.parent_class,
            heading_hierarchy=element.heading_hierarchy,
            part_index=idx,
            total_parts=total_parts,
        )
        chunks.append(Chunk(id=chunk_id, text=text, metadata=metadata))
    return chunks


def chunk_elements(
    elements: Sequence[ParsedElement],
    settings: Settings | None = None,
) -> list[Chunk]:
    """Convert a sequence of ParsedElements into Chunks."""
    cfg = settings or get_settings()
    chunks: list[Chunk] = []
    for element in elements:
        chunks.extend(
            chunk_element(
                element,
                max_chunk_chars=cfg.max_chunk_chars,
                max_chunk_lines=cfg.max_chunk_lines,
            )
        )
    return chunks


def chunk_repository(
    repo_path: Path,
    repository_name: str | None = None,
    settings: Settings | None = None,
) -> list[Chunk]:
    """Parse and chunk an entire cloned repository."""
    cfg = settings or get_settings()
    elements = parse_repository(repo_path, repository_name=repository_name, settings=cfg)
    return chunk_elements(elements, settings=cfg)
