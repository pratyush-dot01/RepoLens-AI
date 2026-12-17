"""FastAPI backend for RepoLens AI."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.ingest import (
    CloneFailedError,
    CloneTimeoutError,
    IngestionError,
    InvalidRepositoryURLError,
    RepositorySizeError,
)
from app.service import (
    InvalidQuestionError,
    RepositoryNotFoundError,
    RepositoryNotIndexedError,
    ask_repository_question,
    get_repository_status,
    index_repository_from_url,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="RepoLens AI API",
    description="Agentic RAG-based GitHub repository Q&A backend.",
    version="0.1.0",
)


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    service: str


class IndexRepositoryRequest(BaseModel):
    """Request body for indexing a public GitHub repository."""

    url: str = Field(..., min_length=1, description="Public GitHub HTTPS URL")


class IndexRepositoryResponse(BaseModel):
    """Response body summarizing repository indexing."""

    repo_id: str
    url: str
    status: str
    files_processed: int
    total_chunks: int
    embedded_chunks: int
    skipped_unchanged: int
    removed_stale: int
    collection_name: str


class RepositoryStatusResponse(BaseModel):
    """Response body describing clone and index status."""

    repo_id: str
    cloned: bool
    indexed: bool
    dense_chunks: int
    bm25_chunks: int
    collection_name: str


class AskRequest(BaseModel):
    """Request body for asking a question about an indexed repository."""

    repo_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)


class CitationModel(BaseModel):
    """Verified citation structure matching Citation.to_dict()."""

    repository: str
    file_path: str
    start_line: int
    end_line: int
    snippet: str
    source_tool: str = ""
    symbol_name: str = ""


class AskResponse(BaseModel):
    """Structured answer response returned by /ask."""

    question: str
    repository_name: str
    answer: str
    abstained: bool
    citations: list[CitationModel]
    rejected_citations: list[dict[str, Any]]
    citation_status: str
    step_count: int
    tool_call_count: int


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok", service="repolens-ai")


@app.post("/repositories/index", response_model=IndexRepositoryResponse)
def index_repository_endpoint(
    payload: IndexRepositoryRequest,
    settings: Settings = Depends(get_settings),
) -> IndexRepositoryResponse:
    """Clone (if needed), parse, chunk, and index a public GitHub repository."""
    try:
        summary = index_repository_from_url(payload.url, settings=settings)
    except InvalidRepositoryURLError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RepositorySizeError as exc:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)) from exc
    except CloneTimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    except CloneFailedError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except IngestionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during repository indexing")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to index repository due to an internal error.",
        ) from exc

    return IndexRepositoryResponse(
        repo_id=summary.repo_id,
        url=summary.url,
        status=summary.status,
        files_processed=summary.files_processed,
        total_chunks=summary.total_chunks,
        embedded_chunks=summary.embedded_chunks,
        skipped_unchanged=summary.skipped_unchanged,
        removed_stale=summary.removed_stale,
        collection_name=summary.collection_name,
    )


@app.get("/repositories/{repo_id:path}/status", response_model=RepositoryStatusResponse)
def repository_status_endpoint(
    repo_id: str,
    settings: Settings = Depends(get_settings),
) -> RepositoryStatusResponse:
    """Return whether a repository is cloned and indexed along with chunk counts."""
    try:
        repo_status = get_repository_status(repo_id, settings=settings)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error reading repository status")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve repository status.",
        ) from exc

    return RepositoryStatusResponse(
        repo_id=repo_status.repo_id,
        cloned=repo_status.cloned,
        indexed=repo_status.indexed,
        dense_chunks=repo_status.dense_chunks,
        bm25_chunks=repo_status.bm25_chunks,
        collection_name=repo_status.collection_name,
    )


@app.post("/ask", response_model=AskResponse)
def ask_question_endpoint(
    payload: AskRequest,
    settings: Settings = Depends(get_settings),
) -> AskResponse:
    """Run the bounded LangGraph agent on an indexed repository."""
    try:
        response = ask_repository_question(
            repo_id=payload.repo_id,
            question=payload.question,
            settings=settings,
        )
    except (InvalidQuestionError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RepositoryNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RepositoryNotIndexedError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error answering repository question")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to answer question due to an internal error.",
        ) from exc

    return AskResponse(**response.to_dict())
