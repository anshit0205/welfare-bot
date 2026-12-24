
"""
tavily_search.py

Confidence-based live web search for Welfare Bot.

Tavily is triggered by answer_agent.py when local
FAISS retrieval confidence is below CONF_HIGH.

Supports:
- Local .env configuration
- Streamlit Cloud Secrets
- Graceful handling of missing API credentials
- Government-focused search
"""

import os

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()


def _get_api_key():
    """Load Tavily credentials locally or from Streamlit Cloud."""

    key = os.getenv("TAVILY_API_KEY", "").strip()

    if key:
        return key

    try:
        import streamlit as st
        key = str(
            st.secrets.get("TAVILY_API_KEY", "")
        ).strip()
    except Exception:
        key = ""

    return key


# Initialize only when credentials exist.
API_KEY = _get_api_key()

_client = (
    TavilyClient(api_key=API_KEY)
    if API_KEY
    else None
)


def is_available() -> bool:
    """Check whether Tavily is configured."""

    return _client is not None


def search_welfare_schemes(
    query: str,
    max_results: int = 4
) -> str:
    """
    Search government welfare information.

    Returns formatted search results for the LLM.
    """

    if not is_available():
        print("[TAVILY] Not configured.")
        return ""

    try:
        results = _client.search(
            query=(
                f"{query} India government scheme "
                "site:gov.in OR site:myscheme.gov.in"
            ),
            max_results=max_results,
            search_depth="advanced",
        )

        chunks = []

        for item in results.get("results", []):
            content = item.get("content", "").strip()
            url = item.get("url", "")

            if content:
                chunks.append(
                    f"[Source: {url}]\n{content[:800]}"
                )

        # Fallback search without government-domain restriction.
        if not chunks:
            results = _client.search(
                query=query,
                max_results=max_results,
                search_depth="basic",
            )

            for item in results.get("results", []):
                content = item.get("content", "").strip()
                url = item.get("url", "")

                if content:
                    chunks.append(
                        f"[Source: {url}]\n{content[:800]}"
                    )

        return "\n\n".join(chunks)

    except Exception as exc:
        print(
            f"[TAVILY ERROR] "
            f"{type(exc).__name__}: {exc}"
        )
        return ""
