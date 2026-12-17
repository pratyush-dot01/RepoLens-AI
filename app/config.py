"""Configuration settings for RepoLens AI."""

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

SUPPORTED_LLM_PROVIDERS = {"openai", "groq"}
DEFAULT_MODELS_BY_PROVIDER = {
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
}


def _parse_positive_int(name: str, default: int) -> int:
    """Parse a positive integer environment variable."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}.")
    return value


def _resolve_dir(raw: str | None, default_relative: str) -> Path:
    """Resolve a storage directory relative to BASE_DIR if not absolute."""
    if not raw or not raw.strip():
        return (BASE_DIR / default_relative).resolve()
    candidate = Path(raw.strip())
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate
    return candidate.resolve()


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    repositories_dir: Path
    max_repo_size_mb: int
    clone_timeout_seconds: int
    max_file_size_kb: int = 512
    max_chunk_chars: int = 4000
    max_chunk_lines: int = 150
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    chroma_dir: Path = (BASE_DIR / "data" / "chroma").resolve()
    bm25_dir: Path = (BASE_DIR / "data" / "bm25").resolve()
    dense_top_k: int = 5
    bm25_top_k: int = 5
    embedding_batch_size: int = 32
    rrf_k: int = 60
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 20
    final_top_k: int = 5
    reranker_batch_size: int = 16
    llm_provider: str = "openai"
    openai_api_key: str | None = field(default=None, repr=False)
    groq_api_key: str | None = field(default=None, repr=False)
    llm_model: str = "gpt-4o-mini"

    def __post_init__(self) -> None:
        normalized = self.llm_provider.strip().lower()
        object.__setattr__(self, "llm_provider", normalized)
        if normalized not in SUPPORTED_LLM_PROVIDERS:
            supported = ", ".join(sorted(SUPPORTED_LLM_PROVIDERS))
            raise ValueError(
                f"Unsupported LLM_PROVIDER {self.llm_provider!r}. Supported providers: {supported}."
            )
    max_agent_steps: int = 4
    max_agent_tokens: int = 4096
    max_tool_calls: int = 6
    max_tool_output_chars: int = 8000
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    @classmethod
    def from_env(cls) -> "Settings":
        """Build a Settings instance from the current environment."""
        model_name = (os.getenv("EMBEDDING_MODEL_NAME") or "BAAI/bge-small-en-v1.5").strip()
        reranker_name = (
            os.getenv("RERANKER_MODEL_NAME") or "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ).strip()
        llm_provider = (os.getenv("LLM_PROVIDER") or "openai").strip().lower()
        if llm_provider not in SUPPORTED_LLM_PROVIDERS:
            supported = ", ".join(sorted(SUPPORTED_LLM_PROVIDERS))
            raise ValueError(
                f"Unsupported LLM_PROVIDER {llm_provider!r}. Supported providers: {supported}."
            )
        default_model = DEFAULT_MODELS_BY_PROVIDER[llm_provider]
        llm_model = (os.getenv("LLM_MODEL") or default_model).strip()
        raw_openai_key = os.getenv("OPENAI_API_KEY")
        openai_key = raw_openai_key.strip() if raw_openai_key and raw_openai_key.strip() else None
        raw_groq_key = os.getenv("GROQ_API_KEY")
        groq_key = raw_groq_key.strip() if raw_groq_key and raw_groq_key.strip() else None
        api_host = (os.getenv("API_HOST") or "127.0.0.1").strip()
        api_port = _parse_positive_int("API_PORT", 8000)
        api_base_url = (os.getenv("API_BASE_URL") or f"http://{api_host}:{api_port}").strip().rstrip("/")
        return cls(
            repositories_dir=_resolve_dir(os.getenv("REPOSITORIES_DIR"), "data/repositories"),
            max_repo_size_mb=_parse_positive_int("MAX_REPO_SIZE_MB", 100),
            clone_timeout_seconds=_parse_positive_int("CLONE_TIMEOUT_SECONDS", 120),
            max_file_size_kb=_parse_positive_int("MAX_FILE_SIZE_KB", 512),
            max_chunk_chars=_parse_positive_int("MAX_CHUNK_CHARS", 4000),
            max_chunk_lines=_parse_positive_int("MAX_CHUNK_LINES", 150),
            embedding_model_name=model_name,
            chroma_dir=_resolve_dir(os.getenv("CHROMA_DIR"), "data/chroma"),
            bm25_dir=_resolve_dir(os.getenv("BM25_DIR"), "data/bm25"),
            dense_top_k=_parse_positive_int("DENSE_TOP_K", 5),
            bm25_top_k=_parse_positive_int("BM25_TOP_K", 5),
            embedding_batch_size=_parse_positive_int("EMBEDDING_BATCH_SIZE", 32),
            rrf_k=_parse_positive_int("RRF_K", 60),
            reranker_model_name=reranker_name,
            rerank_top_n=_parse_positive_int("RERANK_TOP_N", 20),
            final_top_k=_parse_positive_int("FINAL_TOP_K", 5),
            reranker_batch_size=_parse_positive_int("RERANKER_BATCH_SIZE", 16),
            llm_provider=llm_provider,
            openai_api_key=openai_key,
            groq_api_key=groq_key,
            llm_model=llm_model,
            max_agent_steps=_parse_positive_int("MAX_AGENT_STEPS", 4),
            max_agent_tokens=_parse_positive_int("MAX_AGENT_TOKENS", 4096),
            max_tool_calls=_parse_positive_int("MAX_TOOL_CALLS", 6),
            max_tool_output_chars=_parse_positive_int("MAX_TOOL_OUTPUT_CHARS", 8000),
            api_host=api_host,
            api_port=api_port,
            api_base_url=api_base_url,
        )


def get_settings() -> Settings:
    """Return application settings loaded from environment variables."""
    return Settings.from_env()
