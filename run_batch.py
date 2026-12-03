"""Run the agent on every input in tests/inputs.jsonl and write a results CSV.

    python run_batch.py                 # all inputs
    python run_batch.py --limit 3       # first 3 only

Runs are sequential on purpose: Nominatim allows 1 request/second and Overpass
allows only a couple of concurrent queries per client. Parallel runs would
mostly produce 429/502 errors. The Gemini free tier also caps requests per day
(each run makes 2 requests), so the batch stops as soon as the
model reports that daily quota is used up.
"""
import argparse
import sys
import csv
import json
import os
import time
from datetime import date, datetime, timedelta

from itinerary.agent import run
from itinerary.env import load_dotenv
from itinerary.llm import GeminiClient


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # non-Latin place names on Windows consoles
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", default="tests/inputs.jsonl")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--pause", type=float, default=4.0, help="seconds between runs")
    args = p.parse_args()

    with open(args.inputs, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        cases = cases[: args.limit]

    llm = GeminiClient()
    os.makedirs("results", exist_ok=True)
    out_path = f"results/batch_{datetime.now():%Y%m%d-%H%M%S}.csv"
    fields = ["n", "city", "days", "interests", "start", "status", "location",
              "n_violations", "violations", "places", "tokens", "seconds", "log_path"]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for n, case in enumerate(cases, 1):
            start = (date.today() + timedelta(days=case.get("start_offset", 1))).isoformat()
            print(f"[{n}/{len(cases)}] {case['city']} ({case['days']}d: {', '.join(case['interests'])}) ...",
                  end=" ", flush=True)
            r = run(case["city"], case["days"], case["interests"], start, llm)
            c = r["cost"]
            src = r.get("places_source")
            places = f"saved {src['fetched'][:10]}" if src else ("live" if r["status"] in ("ok", "violations") else "")
            print(f"{r['status']}  {c['total_ms'] / 1000:.1f}s  {c['tokens_total']} tok"
                  + (f"  (places: {places})" if src else ""))
            writer.writerow({
                "n": n, "city": case["city"], "days": case["days"],
                "interests": "|".join(case["interests"]), "start": start,
                "status": r["status"], "location": r.get("location", ""),
                "n_violations": len(r.get("violations", [])),
                "violations": " || ".join(r.get("violations", [])) or r.get("error", "") or r.get("reason", ""),
                "places": places,
                "tokens": c["tokens_total"], "seconds": round(c["total_ms"] / 1000, 1),
                "log_path": r["log_path"],
            })
            f.flush()
            if "QuotaExhausted" in (r.get("error") or ""):
                print(f"\nStopping: model quota is used up ({r['error'][:200]}).\n"
                      f"Remaining {len(cases) - n} inputs were not run.")
                break
            time.sleep(args.pause)
    print(f"\nResults: {out_path}")


if __name__ == "__main__":
    main()
