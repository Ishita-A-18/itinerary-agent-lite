# Weather-aware itinerary agent

> **Phase 2 version.** Phase 1, the agent as first built, is the first commit (git tag `phase1`; `git checkout phase1` to run it). Both phases run on `gemini-3.5-flash-lite`, and both were run on the same 22 inputs on the same night, so the batches compare like for like. [PHASE2_TRAIL.md](PHASE2_TRAIL.md) shows how the Phase 1 logs led to each change: symptom, hypothesis, confirming log lines, fix and rejected alternatives.
>
> | | ok | rule violations | failed (clean) | crashed |
> |---|---|---|---|---|
> | Phase 1, [evidence/batch1/](evidence/batch1/) | 7 | 2 | 0 | **13** |
> | Phase 2, [evidence/batch2/](evidence/batch2/) | 16 | 1 | 5 | **0** |
>
> - **Bug fix:** in Phase 1, one Overpass error (502, 504, 429 or a dropped connection) crashed the whole run: 13 of 22 runs. `find_places` now retries up to 4 times across 3 servers (150 s per attempt, 330 s in total), logs every attempt, and ends a run as `failed` (not a crash) if all fail. In batch 2, 8 runs hit an Overpass error and recovered on a retry.
> - **Feature: sparse-data mode.** When a city has too few matching places to fill the days (fewer than 3 usable places per day), a single plan leaves days empty. Output now starts with *places to visit* and *time required* (computed in code from a per-category visit-time table), and the agent offers two options from one model call: **A) relaxed**, spread over all requested days, and **B) ideal day(s)**, with every place on as few days as possible. The code checks both against the outcome rules, and the log records why sparse mode was chosen. Leh (2 usable places for 2 days) is the example.
> - **Also:**
>   - `get_weather` retries too.
>   - When another country has a place with the same name, the output says so (e.g. "Cairo" resolves to Cairo, Illinois, and Cairo, Egypt is listed).
>   - A daily-quota 429 from Gemini fails at once and the batch stops, instead of retrying.
>   - Output is UTF-8, so non-Latin place names (Tokyo, Kyoto) print on Windows consoles.
>   - Output is in plain English: a failed run says why and what to try next instead of printing the raw HTTP error, which stays in the log. A passed check lists the four rules that were verified in code.

**Outcome:** given a city, a number of days (1–3) and interests, produce a day-by-day itinerary in which every place is a real OpenStreetMap location retrieved for that city, outdoor stops fall only on days with under 40% rain chance, each day's stops are at most 15 km apart, and no place repeats. The check is done in code ([itinerary/checker.py](itinerary/checker.py)), not by the model.

## Run it in three commands

You need Python 3.10+ and a free Gemini API key from https://aistudio.google.com/apikey. On the first run, `main.py` asks for the key (hidden input) and saves it to `.env`, which git ignores. Nothing else to set up.

```bash
git clone <this-repo-url> && cd itinerary-agent-lite
pip install -r requirements.txt
python main.py --city Jaipur --days 2 --interests history,food
```

## Other commands

| Command | What it does |
|---|---|
| `python run_batch.py` | Runs all 22 inputs in `tests/inputs.jsonl` and writes `results/batch_*.csv` |
| `python show_log.py --latest` | Prints the latest run's log step by step (`--full` adds prompts) |
| `python -m pytest` | Offline tests (no key, no network): checker rules, retries, sparse mode, logging, `.env` handling, plain-English output |

## How it works

```
input ─► plan (LLM: interests → categories)
      ─► geocode (Nominatim)
      ─► get_weather (Open-Meteo)  ┐ in parallel, each with retries
         find_places (Overpass)    ┘
      ─► mode: normal plan, or sparse (two options)
      ─► itinerary (LLM: assign retrieved places to days)
      ─► check (code: the outcome rules)
      ─► output + log
```

Each run writes `logs/run_<id>.jsonl` with these events: the input, the plan, every tool call (its input, output and duration), every model call (prompt, response and tokens), the decisions made, the check result, and the final output with total time and tokens.

## Data sources (all free)
- [Nominatim](https://nominatim.org/): geocoding, 1 request per second
- [Open-Meteo](https://open-meteo.com/): forecast, no key
- [Overpass API](https://overpass-api.de/): OpenStreetMap places
- [Gemini API](https://ai.google.dev/): model, free tier
