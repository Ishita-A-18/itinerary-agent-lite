"""Fill data/places_cache.json from successful place searches in run logs.

    python seed_places_cache.py                      # logs/ and evidence/
    python seed_places_cache.py path/to/logs ...     # other folders

Only real Overpass answers are used: `find_places` tool calls with ok=True
whose full output is in the log (truncated Phase 1 outputs are skipped).
Each saved entry keeps the time it was fetched and the server that answered.
"""
import glob
import json
import os
import sys

from itinerary import places_cache


def main():
    folders = sys.argv[1:] or ["logs", "evidence"]
    files = sorted(f for d in folders for f in glob.glob(os.path.join(d, "**", "run_*.jsonl"), recursive=True))
    used = skipped = 0
    for path in files:
        for line in open(path, encoding="utf-8"):
            e = json.loads(line)
            if e.get("event") != "tool_call" or e.get("tool") != "find_places" or not e.get("ok"):
                continue
            if not isinstance(e.get("output"), list):
                skipped += 1  # truncated by the Phase 1 logger
                continue
            i = e["input"]
            places_cache.save(i["lat"], i["lon"], i["categories"], e["output"],
                              source=i.get("endpoint", "").split("/")[2] if "//" in i.get("endpoint", "") else "overpass (server not logged in Phase 1)",
                              fetched=e["ts"])
            used += 1
    print(f"{len(files)} logs read: {used} successful searches saved, {skipped} truncated skipped "
          f"-> {places_cache.path()}")


if __name__ == "__main__":
    main()
