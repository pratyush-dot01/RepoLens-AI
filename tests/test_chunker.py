"""Tests for semantic chunking and oversized fallback splitting."""

from pathlib import Path

from app.chunker import Chunk, chunk_element, chunk_repository
from app.config import Settings
from app.parser import ParsedElement


def test_chunk_preserves_separate_text_and_metadata() -> None:
    """Chunk keeps source text separate from flat ChromaDB/BM25-ready metadata."""
    element = ParsedElement(
        repository="octocat/Hello-World",
        file_path="app/service.py",
        start_line=10,
        end_line=12,
        symbol_name="greet",
        symbol_type="method",
        parent_class="Greeter",
        language="python",
        source_code="def greet(self, name: str) -> str:\n    return f'Hello, {name}'",
    )
    chunks = chunk_element(element)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert isinstance(chunk, Chunk)
    assert chunk.text == element.source_code
    assert chunk.metadata.parent_class == "Greeter"
    assert chunk.metadata.start_line == 10
    assert chunk.metadata.end_line == 12
    assert chunk.metadata.part_index == 1
    assert chunk.metadata.total_parts == 1

    flat = chunk.metadata.to_dict()
    assert flat["repository"] == "octocat/Hello-World"
    assert flat["file_path"] == "app/service.py"
    assert flat["symbol_type"] == "method"
    assert flat["parent_class"] == "Greeter"
    assert flat["start_line"] == 10
    assert flat["end_line"] == 12


def test_oversized_element_fallback_preserves_lines_and_content() -> None:
    """Oversized functions/sections split on line boundaries without losing content or line numbers."""
    lines = [f"    step_{i} = {i}" for i in range(1, 11)]
    source = "def big_fn():\n" + "\n".join(lines)
    element = ParsedElement(
        repository="demo/repo",
        file_path="app/big.py",
        start_line=20,
        end_line=30,
        symbol_name="big_fn",
        symbol_type="function",
        parent_class=None,
        language="python",
        source_code=source,
    )

    chunks = chunk_element(element, max_chunk_chars=500, max_chunk_lines=4)

    assert len(chunks) == 3
    assert [c.metadata.part_index for c in chunks] == [1, 2, 3]
    assert all(c.metadata.total_parts == 3 for c in chunks)
    assert [(c.metadata.start_line, c.metadata.end_line) for c in chunks] == [
        (20, 23),
        (24, 27),
        (28, 30),
    ]
    reconstructed = "\n".join(c.text for c in chunks)
    assert reconstructed == source


def test_chunk_repository_end_to_end(tmp_path: Path) -> None:
    """chunk_repository parses Python and Markdown files into unique semantic chunks."""
    (tmp_path / "README.md").write_text("# Demo\n\nOverview.\n", encoding="utf-8")
    (tmp_path / "app.py").write_text(
        "class Engine:\n"
        "    def start(self):\n"
        "        return 'started'\n",
        encoding="utf-8",
    )

    settings = Settings(
        repositories_dir=tmp_path,
        max_repo_size_mb=100,
        clone_timeout_seconds=30,
    )
    chunks = chunk_repository(tmp_path, repository_name="demo/repo", settings=settings)

    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert [(c.metadata.language, c.metadata.symbol_type, c.metadata.symbol_name) for c in chunks] == [
        ("markdown", "section", "Demo"),
        ("python", "class", "Engine"),
        ("python", "method", "start"),
    ]
