"""Shared Gemini REST client supporting both AQ.* auth keys and legacy AIza* keys with model fallback."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

# Ordered strongest -> fastest fallback for new free-tier keys (gemini-2.5-flash is 404 for new users).
GEMINI_MODEL_CHAIN: List[str] = [
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
]


def call_gemini_generate(
    api_key: str,
    parts: List[Dict[str, Any]],
    temperature: float = 0.15,
    timeout_sec: float = 75.0,
    models: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """Call Gemini generateContent using x-goog-api-key header with automatic model fallback.

    Returns (response_text, working_model_name).
    """
    chain = models or GEMINI_MODEL_CHAIN
    headers = {"x-goog-api-key": api_key.strip(), "Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": temperature},
    }

    errors: List[str] = []
    for model in chain:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            with httpx.Client(timeout=timeout_sec) as client:
                resp = client.post(url, headers=headers, json=payload)
        except Exception as exc:
            msg = f"{model}: {type(exc).__name__}"
            logger.warning("Gemini request failed (%s): %s", model, exc)
            errors.append(msg)
            continue

        if resp.status_code == 200:
            data = resp.json()
            try:
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                return text, model
            except Exception as exc:
                errors.append(f"{model}: malformed response ({exc})")
                continue

        # Move to next model on deprecated (404), overloaded (503), or quota-limited (429) models
        if resp.status_code in (404, 429, 503):
            logger.info("Gemini model %s returned HTTP %s; trying next fallback.", model, resp.status_code)
            errors.append(f"{model}: HTTP {resp.status_code}")
            continue

        # Hard auth/bad-request error (400/401/403) — fail fast with clear message
        raise RuntimeError(f"Gemini API returned HTTP {resp.status_code} ({model}): {resp.text[:260]}")

    raise RuntimeError("All Gemini models failed: " + "; ".join(errors))
