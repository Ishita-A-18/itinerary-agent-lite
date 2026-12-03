"""Saved places, for when the OpenStreetMap places service (Overpass) is down.

Batches 1-3 showed that Overpass is the agent's weakest link: in the 6 AM
batch of 3 Dec 2026 all three public servers were unreachable for 7 of 22
runs, so those trips could not be planned at all. Places (museums, forts,
parks) rarely change, so every successful Overpass answer is saved here,
and an outage falls back to the saved copy.

Weather is never cached: it is always fetched live.

Saved per (location, category), not per query: the model picks a slightly
different set of categories on each run, and per-category entries can be
combined to answer any set.

File format (JSON):
    {"26.92,75.79": {"history": {"fetched": "2026-12-03T01:58:12+00:00",
                                  "source": "overpass-api.de",
                                  "places": [...]}}}
"""
import json
import os
import threading
from datetime import datetime, timedelta, timezone

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "data", "places_cache.json")
MAX_AGE_DAYS = 7  # older saved places are never used: the run fails instead

_lock = threading.Lock()


def path():
    return os.environ.get("PLACES_CACHE_PATH", DEFAULT_PATH)


def key(lat, lon):
    """About 1 km of rounding: Nominatim returns the same point for a city every time."""
    return f"{round(float(lat), 2):.2f},{round(float(lon), 2):.2f}"


def _load(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save(lat, lon, categories, places, source, fetched=None):
    """Store one successful answer, split by category. A category that came
    back empty is stored as empty: "Overpass found none" is a real answer."""
    fetched = fetched or datetime.now(timezone.utc).isoformat(timespec="seconds")
    p = path()
    with _lock:
        data = _load(p)
        entry = data.setdefault(key(lat, lon), {})
        for cat in categories:
            old = entry.get(cat)
            if old and old["fetched"] > fetched:
                continue  # keep the newer copy
            entry[cat] = {"fetched": fetched, "source": source,
                          "places": [pl for pl in places if pl.get("category") == cat]}
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1, sort_keys=True)
        os.replace(tmp, p)


def load(lat, lon, categories, now=None, max_age_days=MAX_AGE_DAYS):
    """Saved places for these categories, or None if none of them are saved.

    Returns {"places": [...], "categories": [found], "missing": [not saved],
             "fetched": oldest fetch time used}."""
    now = now or datetime.now(timezone.utc)
    with _lock:
        entry = _load(path()).get(key(lat, lon), {})
    found, missing, places, times = [], [], [], []
    seen = set()
    for cat in categories:
        e = entry.get(cat)
        if not e or now - datetime.fromisoformat(e["fetched"]) > timedelta(days=max_age_days):
            missing.append(cat)
            continue
        found.append(cat)
        times.append(e["fetched"])
        for pl in e["places"]:
            if pl["id"] not in seen:
                seen.add(pl["id"])
                places.append(pl)
    if not found:
        return None
    return {"places": places, "categories": found, "missing": missing, "fetched": min(times)}
