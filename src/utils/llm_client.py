"""
llm_client.py — Shared Gemini client for Welfare Bot.

All three application call paths use Gemini 3.5 Flash-Lite:
- call_fast: conversational answers and slot questions
- call_strong: welfare eligibility and scheme answers
- call_struct: JSON extraction

Uses Google's OpenAI-compatible Gemini API endpoint while preserving
existing function names and usage-logging integration.
"""

import json
import os
import re
import time

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

from src.memory.usage_logger import log_llm_call


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

load_dotenv()


def _get_gemini_api_key() -> str:
    """Read the API key from local .env or Streamlit Cloud Secrets."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key

    try:
        import streamlit as st
        key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        key = ""

    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to your local .env "
            "or Streamlit Cloud Secrets."
        )

    return key


GEMINI_API_KEY = _get_gemini_api_key()

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODEL_FAST = "gemini-3.5-flash-lite"
MODEL_STRONG = "gemini-3.5-flash-lite"
MODEL_STRUCT = "gemini-3.5-flash-lite"

_client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url=GEMINI_BASE_URL,
    timeout=60.0,
    max_retries=0,
)


# -----------------------------------------------------------------------------
# Usage logging
# -----------------------------------------------------------------------------

def _log_usage(response, model, session_id, call_type, latency_ms, user):
    """Record token/latency metadata without storing the raw user message."""
    usage = getattr(response, "usage", None)

    try:
        log_llm_call(
            session_id=session_id,
            call_type=call_type,
            model=model,
            prompt_tokens=(
                getattr(usage, "prompt_tokens", None) if usage else None
            ),
            completion_tokens=(
                getattr(usage, "completion_tokens", None) if usage else None
            ),
            total_tokens=(
                getattr(usage, "total_tokens", None) if usage else None
            ),
            latency_ms=latency_ms,
            cache_hit=False,
            cache_type=None,
            query_text=f"[redacted; chars={len(user)}]",
        )
    except Exception as exc:
        # Analytics must never prevent the user from receiving an answer.
        print(f"[usage_logger ERROR] {type(exc).__name__}: {exc}")


# -----------------------------------------------------------------------------
# Core completion function
# -----------------------------------------------------------------------------

def _call(
    model,
    system,
    user,
    max_tokens=1024,
    temperature=0.2,
    json_mode=False,
    retries=2,
    session_id="unknown",
    call_type="unspecified",
) -> str:
    """Call Gemini with bounded retries and optional JSON response mode."""

    if not isinstance(system, str) or not isinstance(user, str):
        raise TypeError("system and user prompts must be strings")
    if not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if retries < 0:
        raise ValueError("retries cannot be negative")

    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    # Google documents JSON mode for its OpenAI-compatible API.
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(retries + 1):
        try:
            started = time.monotonic()
            response = _client.chat.completions.create(**kwargs)
            latency_ms = (time.monotonic() - started) * 1000

            _log_usage(
                response=response,
                model=model,
                session_id=session_id,
                call_type=call_type,
                latency_ms=latency_ms,
                user=user,
            )

            if not response.choices:
                raise RuntimeError("Gemini returned no completion choices")

            choice = response.choices[0]
            message = choice.message
            content = message.content

            if content is None:
                refusal = getattr(message, "refusal", None)
                if refusal:
                    raise RuntimeError(f"Gemini refused the request: {refusal}")

                raise RuntimeError(
                    "Gemini returned empty message content. "
                    f"Finish reason: {choice.finish_reason}; model: {model}; "
                    f"max_tokens: {max_tokens}."
                )

            if not isinstance(content, str):
                raise RuntimeError(
                    f"Unexpected Gemini response type: {type(content).__name__}"
                )

            content = content.strip()
            if not content:
                raise RuntimeError(
                    f"Gemini returned blank content; finish reason: {choice.finish_reason}"
                )

            return content

        except APIStatusError as exc:
            status = exc.status_code
            request_id = getattr(exc, "request_id", None)
            print(
                f"[GEMINI API ERROR] status={status}, model={model}, "
                f"call_type={call_type}, request_id={request_id}"
            )

            retryable = status in (408, 409, 429) or status >= 500
            if not retryable or attempt == retries:
                # Avoid printing credentials or full request payloads.
                raise

            time.sleep(min(2 ** attempt, 8))

        except APIConnectionError as exc:
            print(f"[GEMINI CONNECTION ERROR] {type(exc).__name__}: {exc}")
            if attempt == retries:
                raise
            time.sleep(min(2 ** attempt, 8))

    raise RuntimeError("Gemini request failed after all retry attempts")


# -----------------------------------------------------------------------------
# Public functions — signatures kept compatible with existing agents
# -----------------------------------------------------------------------------

def call_fast(
    system: str,
    user: str,
    max_tokens: int = 512,
    json_mode: bool = False,
    session_id: str = "unknown",
    call_type: str = "unspecified",
) -> str:
    """Fast, low-complexity conversation, classification and slot questions."""
    return _call(
        MODEL_FAST,
        system,
        user,
        max_tokens=max_tokens,
        json_mode=json_mode,
        session_id=session_id,
        call_type=call_type,
    )


def call_strong(
    system: str,
    user: str,
    max_tokens: int = 2048,
    json_mode: bool = False,
    session_id: str = "unknown",
    call_type: str = "unspecified",
) -> str:
    """Eligibility reasoning and welfare-scheme responses."""
    return _call(
        MODEL_STRONG,
        system,
        user,
        max_tokens=max_tokens,
        json_mode=json_mode,
        session_id=session_id,
        call_type=call_type,
    )


def call_struct(
    system: str,
    user: str,
    max_tokens: int = 2048,
    session_id: str = "unknown",
    call_type: str = "unspecified",
) -> str:
    """Structured JSON extraction."""
    return _call(
        MODEL_STRUCT,
        system,
        user,
        max_tokens=max_tokens,
        json_mode=True,
        session_id=session_id,
        call_type=call_type,
    )


# -----------------------------------------------------------------------------
# JSON parser — retained for existing project callers
# -----------------------------------------------------------------------------

def parse_json_response(raw: str) -> dict:
    """Parse a JSON object from model output, tolerating markdown fences."""
    if not raw or not isinstance(raw, str):
        return {}

    cleaned = raw.strip()
    cleaned = re.sub(
        r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE
    )
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        cleaned = cleaned[start : end + 1]

    for candidate in (
        cleaned,
        re.sub(r",\s*([}\]])", r"\1", cleaned),
    ):
        try:
            result = json.loads(candidate)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    try:
        import json_repair
        result = json_repair.repair_json(cleaned, return_objects=True)
        if isinstance(result, dict):
            return result
    except Exception as exc:
        print(f"[JSON REPAIR ERROR] {type(exc).__name__}: {exc}")

    print("[JSON PARSER] Unable to parse model response.")
    return {}
