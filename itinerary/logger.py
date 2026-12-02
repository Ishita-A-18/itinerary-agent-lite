"""Run logger: one JSONL file per run, one JSON object per line.

Every line has: run_id, step number, UTC timestamp, elapsed ms since the run
started, and an event name. A stranger can read the file top to bottom and
follow what the agent did.

Thread-safe: weather and places are fetched in parallel, so two threads may
log at the same moment. A lock keeps lines from interleaving.
"""
import json
import os
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone

# Phase 1 cut fields at 6,000 chars; batch 1 showed that truncated find_places
# output in 5 of 8 successful runs, so a reader could not verify that every
# itinerary stop was retrieved. Now only absurdly large fields are cut;
# show_log.py still prints short previews for people.
MAX_FIELD_CHARS = 500_000


def _shrink(value):
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= MAX_FIELD_CHARS:
        return value
    return {"_truncated": True, "total_chars": len(text), "preview": text[:MAX_FIELD_CHARS]}


class RunLogger:
    def __init__(self, log_dir="logs"):
        os.makedirs(log_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{stamp}-{uuid.uuid4().hex[:6]}"
        self.path = os.path.join(log_dir, f"run_{self.run_id}.jsonl")
        self._lock = threading.RLock()
        self._t0 = time.perf_counter()
        self._step = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.llm_calls = 0
        self.tool_calls = 0

    def elapsed_ms(self):
        return round((time.perf_counter() - self._t0) * 1000)

    def log(self, event, **fields):
        with self._lock:
            self._step += 1
            record = {
                "run_id": self.run_id,
                "step": self._step,
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "elapsed_ms": self.elapsed_ms(),
                "event": event,
            }
            record.update({k: _shrink(v) for k, v in fields.items()})
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def tool(self, name, fn, **kwargs):
        """Call a tool, logging its input, output (or error) and duration."""
        start = time.perf_counter()
        with self._lock:
            self.tool_calls += 1
        try:
            result = fn(**kwargs)
        except Exception as exc:
            self.log("tool_call", tool=name, input=kwargs, ok=False,
                     error=f"{type(exc).__name__}: {exc}",
                     duration_ms=round((time.perf_counter() - start) * 1000))
            raise
        self.log("tool_call", tool=name, input=kwargs, ok=True, output=result,
                 duration_ms=round((time.perf_counter() - start) * 1000))
        return result

    def llm(self, name, client, system, prompt):
        """Call the model, logging prompt, response, tokens and duration."""
        start = time.perf_counter()
        try:
            data, usage = client.generate_json(system, prompt)
        except Exception as exc:
            self.log("llm_call", step_name=name, model=client.model, ok=False,
                     system=system, prompt=prompt,
                     error=f"{type(exc).__name__}: {exc}",
                     duration_ms=round((time.perf_counter() - start) * 1000))
            raise
        with self._lock:
            self.llm_calls += 1
            self.tokens_in += usage.get("input_tokens", 0)
            self.tokens_out += usage.get("output_tokens", 0)
        self.log("llm_call", step_name=name, model=client.model, ok=True,
                 system=system, prompt=prompt, response=data, usage=usage,
                 duration_ms=round((time.perf_counter() - start) * 1000))
        return data

    def error(self, exc):
        self.log("error", error=f"{type(exc).__name__}: {exc}",
                 traceback=traceback.format_exc())

    def summary(self):
        return {
            "total_ms": self.elapsed_ms(),
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "tokens_total": self.tokens_in + self.tokens_out,
        }
