# Weather-aware itinerary agent

> **Phase 2 version.** Phase 1, the agent as first built, is the first commit (git tag `phase1`; `git checkout phase1` to run it). Both phases run on `gemini-3.5-flash-lite` and on the same 22 inputs. [PHASE2_TRAIL.md](PHASE2_TRAIL.md) shows how the logs led to each change: symptom, hypothesis, confirming log lines, fix and rejected alternatives.
>
> | | ok | rule violations | failed (clean) | crashed |
> |---|---|---|---|---|
> | Phase 1, [evidence/batch1/](evidence/batch1/) | 7 | 2 | 0 | **13** |
> | Phase 2, [evidence/phase2/](evidence/phase2/) ([CSV](evidence/phase2/batch_20261203-113549.csv)) | 20 | 0 | 2 | **0** |
>
> Of the 20 ok runs, 14 used live places (12 only because the second server answered after the main one failed) and 6 used saved places while every server was down. The 2 failures, Springfield and Reykjavik, found only outdoor places with rain forecast; the indoor search hit the outage, and no indoor places had ever been saved for them, so they ended `failed` with the reason rather than an invented plan.
>
> Phase 2 was built and tested in steps. Its development runs are in [evidence/batch2/](evidence/batch2/) and [evidence/dev/](evidence/dev/).
>
> - **Bug fix: one Overpass error crashed the whole run** (13 of 22 runs in Phase 1). Three layers now:
>   1. **Retry:** up to 4 attempts across 3 servers (150 s per attempt, 330 s in total), each one logged.
>   2. **A lighter query:** a 64 MB memory limit, and partial results are retried, not used.
>   3. **Saved places:** every successful search is saved ([data/places_cache.json](data/places_cache.json)). The live search is always tried first. Only if every server fails is a saved copy used, and only if it is under 7 days old. The output says so ("SAVED PLACES … saved <date>. The weather is live"), and the CSV's `places` column records it.
>
>   With no live answer and no saved copy, the run ends `failed` with a plain-English reason, never a crash.
> - **Feature: sparse-data mode.** When there are fewer than 3 usable places per day, the output starts with *places to visit* and *time required*, and offers two options, both checked in code:
>   - **A) relaxed:** spread over all the days.
>   - **B) ideal day(s):** every place on as few days as possible.
>
>   *Ideal day(s)* is built in code by exact search (at most 8 places). So is *relaxed*, if the model's version still breaks a rule after one repair round. If every place is outdoors and every day is rainy, the agent searches indoor places instead ("RAIN PLAN").
> - **Also:**
>   - **The city choice:** an ambiguous name resolves to the most important city or town ("Cairo" is Egypt, not Illinois), and same-named places elsewhere are listed.
>   - **One repair round:** a failed check is sent back to the model once.
>   - **At most 5 stops a day,** enforced by the check.
>   - **Weather retries too.**
>   - **A daily-quota 429 stops the batch.**
>   - **UTF-8 output.**
>   - **Plain-English messages.**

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
| `python -m pytest` | 62 offline tests (no key, no network): checker rules, retries, sparse mode, the code-built options, city choice, repair, rain fallback, saved places, logging, `.env` handling, plain-English output |
| `python seed_places_cache.py` | Rebuilds the saved places from the successful searches in `logs/` and `evidence/` |

## How it works

```
input ─► plan (LLM: interests → categories)
      ─► geocode (Nominatim)
      ─► get_weather (Open-Meteo)  ┐ in parallel, each with retries;
         find_places (Overpass)    ┘ saved places only if every server fails
      ─► mode: normal plan, or sparse (two options; ideal day(s) built in code)
      ─► itinerary (LLM: assign retrieved places to days)
      ─► check (code: the outcome rules) ─► one repair round if it fails
      ─► output + log
```

Each run writes `logs/run_<id>.jsonl` with these events: the input, the plan, every tool call (its input, output and duration), every model call (prompt, response and tokens), the decisions made, the check result, and the final output with total time and tokens.

## Data sources (all free)
- [Nominatim](https://nominatim.org/): geocoding, 1 request per second
- [Open-Meteo](https://open-meteo.com/): forecast, no key
- [Overpass API](https://overpass-api.de/): OpenStreetMap places
- [Gemini API](https://ai.google.dev/): model, free tier
