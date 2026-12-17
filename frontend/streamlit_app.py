"""Minimal Streamlit frontend for RepoLens AI."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
import requests
import streamlit as st

load_dotenv()

API_BASE_URL = (os.getenv("API_BASE_URL") or "http://127.0.0.1:8000").strip().rstrip("/")

st.set_page_config(
    page_title="RepoLens AI",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAFC;
        color: #1E293B;
    }
    .block-container {
        max-width: 860px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }
    .repolens-header {
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.75rem;
        margin-bottom: 1.25rem;
    }
    .repolens-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: #0F172A;
        margin: 0;
    }
    .repolens-subtitle {
        font-size: 0.92rem;
        color: #475569;
        margin: 0.25rem 0 0 0;
    }
    .repolens-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .citation-meta {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.82rem;
        color: #334155;
    }
    div.stButton > button[kind="primary"] {
        background-color: #2563EB;
        border-color: #2563EB;
        color: #FFFFFF;
    }
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background-color: #F8FAFC;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] textarea {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
        caret-color: #1E293B !important;
    }
    [data-testid="stTextInput"] div[data-baseweb="input"],
    [data-testid="stChatInput"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 6px !important;
    }
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: #64748B !important;
        opacity: 1 !important;
    }
    [data-testid="stChatMessage"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {
        color: #1E293B !important;
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: #334155 !important;
        opacity: 1 !important;
    }
    [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 6px !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary code {
        color: #1E293B !important;
    }
    [data-testid="stExpander"] summary code {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
        padding: 0.1rem 0.3rem;
        border-radius: 4px;
    }
    [data-testid="stExpander"] pre,
    [data-testid="stExpander"] code {
        color: #0F172A !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_state() -> None:
    if "active_repo" not in st.session_state:
        st.session_state.active_repo = None
    if "repo_summary" not in st.session_state:
        st.session_state.repo_summary = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def _extract_error_detail(response: requests.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict) and data.get("detail"):
            return str(data["detail"])
    except ValueError:
        pass
    return response.text or f"HTTP {response.status_code}"


def _render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    st.caption(f"Verified Citations ({len(citations)})")
    for cit in citations:
        file_path = cit.get("file_path", "unknown")
        start_line = cit.get("start_line", "?")
        end_line = cit.get("end_line", "?")
        symbol_name = cit.get("symbol_name", "")
        symbol_suffix = f" · `{symbol_name}`" if symbol_name else ""
        label = f"`{file_path}` (L{start_line}–L{end_line}){symbol_suffix}"
        with st.expander(label, expanded=False):
            lang = "markdown" if str(file_path).endswith(".md") else "python"
            st.code(cit.get("snippet", ""), language=lang)


def main() -> None:
    _init_state()

    st.markdown(
        """
        <div class="repolens-header">
            <h1 class="repolens-title">RepoLens AI</h1>
            <p class="repolens-subtitle">Ask questions about any GitHub repository.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container():
        st.subheader("Repository", anchor=False)
        col1, col2 = st.columns([4, 1], vertical_alignment="bottom")
        with col1:
            repo_url = st.text_input(
                "GitHub Repository URL",
                placeholder="https://github.com/pallets/flask",
                label_visibility="collapsed",
            )
        with col2:
            index_clicked = st.button("Index Repository", type="primary", use_container_width=True)

        if index_clicked:
            if not repo_url.strip():
                st.error("Please enter a public GitHub HTTPS repository URL.")
            else:
                with st.spinner("Cloning, parsing, and indexing repository..."):
                    try:
                        resp = requests.post(
                            f"{API_BASE_URL}/repositories/index",
                            json={"url": repo_url.strip()},
                            timeout=300,
                        )
                        if resp.ok:
                            summary = resp.json()
                            st.session_state.active_repo = summary["repo_id"]
                            st.session_state.repo_summary = summary
                            st.session_state.chat_history = []
                            st.success(
                                f"Indexed `{summary['repo_id']}`: "
                                f"{summary['files_processed']} files, "
                                f"{summary['total_chunks']} chunks."
                            )
                        else:
                            st.error(_extract_error_detail(resp))
                    except requests.RequestException as exc:
                        st.error(f"Could not reach backend API at {API_BASE_URL}: {exc}")

        if st.session_state.active_repo and st.session_state.repo_summary:
            summary = st.session_state.repo_summary
            st.info(
                f"Active repository: **{summary['repo_id']}** · "
                f"Status: `{summary['status']}` · "
                f"Files: {summary['files_processed']} · "
                f"Chunks: {summary['total_chunks']}"
            )

    st.divider()
    st.subheader("Ask a Question", anchor=False)

    for entry in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            if entry["abstained"]:
                st.warning(entry["answer"])
            else:
                st.write(entry["answer"])
                _render_citations(entry.get("citations", []))

    question = st.chat_input(
        "Ask about functions, classes, architecture, or docs...",
        disabled=st.session_state.active_repo is None,
    )

    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Investigating repository..."):
                try:
                    resp = requests.post(
                        f"{API_BASE_URL}/ask",
                        json={
                            "repo_id": st.session_state.active_repo,
                            "question": question,
                        },
                        timeout=120,
                    )
                    if resp.ok:
                        data = resp.json()
                        record = {
                            "question": question,
                            "answer": data["answer"],
                            "abstained": data["abstained"],
                            "citations": data.get("citations", []),
                        }
                        st.session_state.chat_history.append(record)
                        if record["abstained"]:
                            st.warning(record["answer"])
                        else:
                            st.write(record["answer"])
                            _render_citations(record["citations"])
                    else:
                        st.error(_extract_error_detail(resp))
                except requests.RequestException as exc:
                    st.error(f"Could not reach backend API at {API_BASE_URL}: {exc}")


if __name__ == "__main__":
    main()
