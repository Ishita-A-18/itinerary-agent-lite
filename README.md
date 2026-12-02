# Weather-aware itinerary agent

> **Phase 1 version.** This is the agent exactly as it ran the first 22-input batch. Its logs and results are in [evidence/batch1/](evidence/batch1/) (run 2026-12-02 on `gemini-3.5-flash-lite`): 7 ok, 2 rule violations, 13 crashed. All 13 crashes were the Overpass places API failing (502, 504, 429 or a dropped connection), which this version does not retry. The four 429s (Too Many Requests) came while another batch was querying Overpass at the same time. The violations: "Cairo" geocoded to Cairo, Illinois and put outdoor stops on a 93%-rain day; "Springfield" (Illinois) returned no days at all.

**Outcome:** given a city, a number of days (1–3) and interests, produce a day-by-day itinerary in which every place is a real OpenStreetMap location retrieved for that city, outdoor stops fall only on days with under 40% rain chance, each day's stops are at most 15 km apart, and no place repeats. The check is done in code ([itinerary/checker.py](itinerary/checker.py)), not by the model.

## Run it in three commands

You need Python 3.10+ and a free Gemini API key from https://aistudio.google.com/apikey. Copy `.env.example` to `.env` and paste the key in.

```bash
git clone <this-repo-url> && cd itinerary-agent
pip install -r requirements.txt
python main.py --city Jaipur --days 2 --interests history,food
```

## Other commands

| Command | What it does |
|---|---|
| `python run_batch.py` | Runs all 22 inputs in `tests/inputs.jsonl` and writes `results/batch_*.csv` |
| `python show_log.py --latest` | Prints the latest run's log step by step (`--full` adds prompts) |
| `python -m pytest` | Offline tests: checker rules and an end-to-end run with faked tools |

## How it works

```
input ─► plan (LLM: interests → categories)
      ─► geocode (Nominatim)
      ─► get_weather (Open-Meteo)  ┐ in parallel
         find_places (Overpass)    ┘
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
