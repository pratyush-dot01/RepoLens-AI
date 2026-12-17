"""Tests for AST-based Python and heading-based Markdown parsing."""

from pathlib import Path

from app.config import Settings
from app.parser import (
    parse_markdown_source,
    parse_python_source,
    parse_repository,
)


def _assert_exact_line_slice(source: str, start_line: int, end_line: int, extracted: str) -> None:
    lines = source.splitlines()
    assert extracted == "\n".join(lines[start_line - 1 : end_line])


def test_python_module_doc_functions_classes_and_methods() -> None:
    """Module docs, top-level functions, classes, and methods are extracted with exact lines."""
    source = (
        '"""Module level documentation.\n\nSecond line of doc."""\n\n'
        "def helper(x: int) -> int:\n"
        "    return x + 1\n\n"
        "class Calculator:\n"
        '    """Simple calculator."""\n\n'
        "    def add(self, a: int, b: int) -> int:\n"
        "        return a + b\n\n"
        "    async def async_mul(self, a: int, b: int) -> int:\n"
        "        return a * b\n"
    )
    elements = parse_python_source(source, repository="demo/repo", file_path="src/calc.py")

    assert [(e.symbol_type, e.symbol_name, e.parent_class) for e in elements] == [
        ("module", "calc", None),
        ("function", "helper", None),
        ("class", "Calculator", None),
        ("method", "add", "Calculator"),
        ("method", "async_mul", "Calculator"),
    ]

    for elem in elements:
        assert elem.language == "python"
        assert elem.repository == "demo/repo"
        assert elem.file_path == "src/calc.py"
        _assert_exact_line_slice(source, elem.start_line, elem.end_line, elem.source_code)

    # Class header ends before first method so there is no overlap with method chunks
    calc_class = elements[2]
    add_method = elements[3]
    assert calc_class.end_line < add_method.start_line


def test_nested_functions_not_duplicated() -> None:
    """Nested functions stay inside their enclosing function without creating duplicate chunks."""
    source = (
        "def outer(val: int) -> int:\n"
        "    def inner(x: int) -> int:\n"
        "        return x * 2\n"
        "    return inner(val)\n"
    )
    elements = parse_python_source(source, repository="demo/repo", file_path="app/nested.py")

    assert len(elements) == 1
    assert elements[0].symbol_type == "function"
    assert elements[0].symbol_name == "outer"
    assert "def inner(x: int)" in elements[0].source_code
    _assert_exact_line_slice(source, elements[0].start_line, elements[0].end_line, elements[0].source_code)


def test_python_syntax_error_handled_gracefully(tmp_path: Path) -> None:
    """A malformed Python file does not crash parsing of valid files in the repository."""
    (tmp_path / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")
    (tmp_path / "valid.py").write_text("def ok():\n    return 42\n", encoding="utf-8")

    settings = Settings(
        repositories_dir=tmp_path,
        max_repo_size_mb=100,
        clone_timeout_seconds=30,
    )
    elements = parse_repository(tmp_path, repository_name="demo/repo", settings=settings)

    assert len(elements) == 1
    assert elements[0].file_path == "valid.py"
    assert elements[0].symbol_name == "ok"


def test_markdown_headings_nested_and_fenced_code() -> None:
    """Markdown splits on headings, tracks hierarchy, and ignores # inside fenced code blocks."""
    source = (
        "# RepoLens\n"
        "Intro text.\n\n"
        "## Setup\n"
        "```bash\n"
        "# This comment is not a heading\n"
        "pip install -r requirements.txt\n"
        "```\n\n"
        "### Env Vars\n"
        "Set `MAX_REPO_SIZE_MB`.\n"
    )
    elements = parse_markdown_source(source, repository="demo/repo", file_path="README.md")

    assert [e.symbol_name for e in elements] == ["RepoLens", "Setup", "Env Vars"]
    assert [e.heading_hierarchy for e in elements] == [
        ("RepoLens",),
        ("RepoLens", "Setup"),
        ("RepoLens", "Setup", "Env Vars"),
    ]
    for elem in elements:
        assert elem.language == "markdown"
        assert elem.symbol_type == "section"
        _assert_exact_line_slice(source, elem.start_line, elem.end_line, elem.source_code)


def test_markdown_without_headings() -> None:
    """Markdown files without headings produce a single document chunk."""
    source = "Just some plain documentation.\n\nWith two paragraphs.\n"
    elements = parse_markdown_source(source, repository="demo/repo", file_path="NOTES.md")

    assert len(elements) == 1
    elem = elements[0]
    assert elem.symbol_name == "NOTES.md"
    assert elem.symbol_type == "markdown"
    assert elem.heading_hierarchy == ()
    assert elem.start_line == 1
    assert elem.end_line == 3
    _assert_exact_line_slice(source, elem.start_line, elem.end_line, elem.source_code)


def test_ignored_directories_files_and_large_files(tmp_path: Path) -> None:
    """Ignored dirs, test files, binary files, non-supported extensions, and oversized files are skipped."""
    for ignored_dir in [".git", "venv", ".venv", "node_modules", "__pycache__", "tests"]:
        d = tmp_path / ignored_dir
        d.mkdir(parents=True, exist_ok=True)
        (d / "ignored.py").write_text("def skip():\n    pass\n", encoding="utf-8")

    (tmp_path / "test_sample.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")
    (tmp_path / "sample_test.py").write_text("def test_y():\n    assert True\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored extension", encoding="utf-8")
    (tmp_path / "binary.py").write_bytes(b"def bad():\x00\xff\xfe")
    (tmp_path / "large.py").write_text("x = 1\n" * 500, encoding="utf-8")
    (tmp_path / "main.py").write_text("def run():\n    return True\n", encoding="utf-8")

    settings = Settings(
        repositories_dir=tmp_path,
        max_repo_size_mb=100,
        clone_timeout_seconds=30,
        max_file_size_kb=1,
    )
    elements = parse_repository(tmp_path, repository_name="demo/repo", settings=settings)

    assert len(elements) == 1
    assert elements[0].file_path == "main.py"
    assert elements[0].symbol_name == "run"


def test_duplicate_files_not_processed_twice(tmp_path: Path) -> None:
    """Each unique file in a repository is processed at most once."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    target = pkg / "mod.py"
    target.write_text("def ping():\n    return 'pong'\n", encoding="utf-8")

    link = pkg / "mod_link.py"
    try:
        link.symlink_to(target)
    except OSError:
        # Symlink creation may require elevated privileges on some Windows setups
        pass

    settings = Settings(
        repositories_dir=tmp_path,
        max_repo_size_mb=100,
        clone_timeout_seconds=30,
    )
    elements = parse_repository(tmp_path, repository_name="demo/repo", settings=settings)

    assert len(elements) == 1
    assert elements[0].file_path == "pkg/mod.py"
