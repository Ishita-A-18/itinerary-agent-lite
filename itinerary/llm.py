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


class GeminiClient:
    def __init__(self, api_key=None, model=None, temperature=0.2):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise LLMError("GEMINI_API_KEY is not set. Put it in a .env file (see .env.example).")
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
            if resp.status_code in (429, 500, 503):  # rate limit / overloaded: back off
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                time.sleep(2 ** attempt * 5)
                continue
            if resp.status_code != 200:
                raise LLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            payload = resp.json()
            try:
                text = payload["candidates"][0]["content"]["parts"][0]["text"]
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
