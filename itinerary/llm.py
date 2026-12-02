"""Model client. Gemini over plain HTTP (free tier), JSON-only responses.

Kept tiny on purpose: one method, generate_json(system, prompt) -> (dict, usage).
Anything with that method can stand in for it (see FakeLLM, used in tests).
"""
import json
import os
import time

import requests

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """Daily quota used up: retrying within this run cannot succeed."""


MAX_RETRY_WAIT_S = 60


def parse_rate_limit(body):
    """From a Gemini 429 body, return (retry_delay_seconds or None, quota_ids, message)."""
    try:
        err = json.loads(body).get("error", {})
    except (ValueError, AttributeError):
        return None, [], body[:300]
    delay, quota_ids = None, []
    for d in err.get("details", []):
        if d.get("@type", "").endswith("RetryInfo"):
            try:
                delay = float(str(d.get("retryDelay", "")).rstrip("s"))
            except ValueError:
                pass
        if d.get("@type", "").endswith("QuotaFailure"):
            quota_ids += [v.get("quotaId", "") for v in d.get("violations", [])]
    return delay, quota_ids, err.get("message", "")[:600]


class GeminiClient:
    def __init__(self, api_key=None, model=None, temperature=0.2):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise LLMError("GEMINI_API_KEY is not set. Put it in a .env file (see .env.example).")
        # Phase 1 used gemini-2.5-flash. Its free tier allows only 20 requests a
        # day (2 per run), which ran out at run 16 of batch 1, so Phase 2 runs
        # on gemini-3.5-flash-lite. Token counts are not comparable across phases.
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.temperature = temperature

    def generate_json(self, system, prompt, retries=3):
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": self.temperature,
            },
        }
        last_err = None
        for attempt in range(retries):
            resp = requests.post(
                GEMINI_URL.format(model=self.model),
                headers={"x-goog-api-key": self.api_key},
                json=body,
                timeout=120,
            )
            if resp.status_code == 429:
                delay, quota_ids, message = parse_rate_limit(resp.text)
                last_err = f"HTTP 429 {quota_ids}: {message}"
                # A per-day quota (or a server-advised wait longer than we are
                # willing to block) will not clear by retrying now: fail fast.
                if any("PerDay" in q for q in quota_ids) or (delay or 0) > MAX_RETRY_WAIT_S:
                    raise QuotaExhausted(last_err)
                time.sleep(delay if delay is not None else 2 ** attempt * 5)
                continue
            if resp.status_code in (500, 503):  # overloaded: back off
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                time.sleep(2 ** attempt * 5)
                continue
            if resp.status_code != 200:
                raise LLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            payload = resp.json()
            try:
                parts = payload["candidates"][0]["content"]["parts"]
                # Newer models may return thought parts before the answer.
                text = "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
            except (KeyError, IndexError):
                raise LLMError(f"Unexpected response shape: {json.dumps(payload)[:500]}")
            meta = payload.get("usageMetadata", {})
            usage = {
                "input_tokens": meta.get("promptTokenCount", 0),
                "output_tokens": meta.get("candidatesTokenCount", 0)
                                 + meta.get("thoughtsTokenCount", 0),
            }
            try:
                return json.loads(text), usage
            except json.JSONDecodeError as exc:
                raise LLMError(f"Model returned invalid JSON: {exc}; text={text[:300]}")
        raise LLMError(f"Gave up after {retries} attempts: {last_err}")


class FakeLLM:
    """Test double: responder(system, prompt) -> dict."""

    model = "fake"

    def __init__(self, responder):
        self.responder = responder

    def generate_json(self, system, prompt):
        return self.responder(system, prompt), {"input_tokens": len(prompt) // 4, "output_tokens": 50}
