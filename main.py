"""Plan a trip from the command line.

    python main.py --city Jaipur --days 2 --interests history,food
"""
import argparse
import sys
from datetime import date, timedelta

from itinerary.agent import run
from itinerary.checker import MAX_KM, MAX_STOPS_PER_DAY, RAIN_LIMIT
from itinerary.env import ensure_api_key, load_dotenv
from itinerary.llm import GeminiClient


def explain_failure(result):
    """(why, what to do) in plain English. The raw error stays in the log."""
    text = result.get("error") or result.get("reason") or ""
    attempts = text.split(" attempts")[0].rsplit(" ", 1)[-1] if " attempts" in text else "several"
    if text.startswith("places service unavailable"):
        return (f"The OpenStreetMap places service was busy and did not answer, "
                f"even after {attempts} tries on 3 different servers, and no places "
                f"for this city were saved from an earlier search.",
                "This is a problem on the free public server, not with your request. "
                "Try again in a few minutes.")
    if text.startswith("weather service unavailable"):
        return (f"The weather service (Open-Meteo) did not answer after {attempts} tries.",
                "Try again in a few minutes.")
    if text.startswith("could not find a place called"):
        return ("I could not find a city with that name.",
                'Check the spelling, or add the country, e.g. --city "Hyderabad, India".')
    if text.startswith("no places found"):
        return ("No places on the map matched those interests in this city.",
                "Try broader interests, e.g. --interests sightseeing,history,food.")
    if text.startswith("every place found is outdoors"):
        return (f"Every place that matched is outdoors, and every day you picked has a "
                f"{RAIN_LIMIT}%+ chance of rain.",
                "Pick other dates with --start, or add indoor interests such as museums or food.")
    if text.startswith("QuotaExhausted") or "HTTP 429" in text:
        return ("The free Gemini quota for today is used up.",
                "Try again tomorrow, or set GEMINI_MODEL to another model.")
    return ("Something unexpected went wrong.", "The log below has the full details.")


def print_result(result):
    print()
    if result["status"] in ("crashed", "failed"):
        why, todo = explain_failure(result)
        print("Sorry, I could not plan this trip.")
        print(f"  Why:  {why}")
        print(f"  Next: {todo}")
        print("  (Technical details are in the log below; `python show_log.py --latest` shows them.)")
    else:
        print(f"Trip to {result['location']}\n")
        if result.get("other_matches"):
            print("NOTE: other places have this name too:")
            for m in result["other_matches"]:
                print(f"  - {m}")
            print('  If you meant one of these, add the country, e.g. --city "Cairo, Egypt".\n')

        src = result.get("places_source")
        if src:
            print(f"SAVED PLACES: the OpenStreetMap places service is down right now, so these places "
                  f"come from an earlier search (saved {src['fetched'][:10]}). The weather is live.")
            if src["missing"]:
                print(f"  Not saved, so not included: {', '.join(src['missing'])}.")
            print()

        if result.get("rain_fallback"):
            print(f"RAIN PLAN: every place matching your interests is outdoors, and every day has a "
                  f"{RAIN_LIMIT}%+ chance of rain, so these are indoor places instead.\n")

        print(f"PLACES TO VISIT ({len(result['places'])})")
        for p in result["places"]:
            tag = "outdoor" if p["outdoor"] else "indoor"
            print(f"  - {p['name']}  [{p['category']}, {tag}]  ~{p['visit_hours']:g} h")
        if result.get("skipped"):
            print(f"  (skipped, outdoor and rainy every day: {', '.join(result['skipped'])})")

        t = result["time_required"]
        print(f"\nTIME REQUIRED: about {t['hours']:g} h of visiting and travel "
              f"= {t['days']} day(s) at {t['day_hours']:g} h a day (you asked for {t['requested_days']})")

        if result["mode"] == "sparse":
            print(f"\nOnly {len(result['places'])} matching places were found, too few to fill "
                  f"{t['requested_days']} full day(s). Two ways to plan it:")
        for n, opt in enumerate(result["options"]):
            label = f"OPTION {chr(65 + n)}: " if len(result["options"]) > 1 else ""
            print(f"\n{label}{opt['title'].upper()}")
            for day in opt["days"]:
                print(f"== {day['date']}  (rain chance {day['rain_prob']}%, "
                      f"{day['temp_c'][0]}-{day['temp_c'][1]} C, ~{day['hours']:g} h)")
                if not day["stops"]:
                    print("  free day")
                for i, s in enumerate(day["stops"], 1):
                    tag = "outdoor" if s["outdoor"] else "indoor"
                    print(f"  {i}. {s['name']}  [{s['category']}, {tag}]  - {s['reason']}")
                    if s["osm_url"]:
                        print(f"     {s['osm_url']}")
        print()
        if result.get("notes"):
            print(f"Notes: {result['notes']}\n")
        if result["violations"]:
            print(f"CHECK FAILED: this plan breaks {len(result['violations'])} rule(s), "
                  "so double-check it before you travel:")
            for v in result["violations"]:
                print(f"  - {v}")
        else:
            print("CHECK PASSED (verified in code, not by the AI):")
            print("  - every place is a real OpenStreetMap location found for this city")
            print(f"  - outdoor stops are only on days with under {RAIN_LIMIT}% chance of rain")
            print(f"  - each day's stops are at most {MAX_KM:g} km apart")
            print("  - no place appears twice")
            print(f"  - no day has more than {MAX_STOPS_PER_DAY} stops")
        rep = result.get("repair")
        if rep:
            outcome = "used the corrected plan" if rep["used"] else "kept the first plan (the fix was worse)"
            print(f"  (The first plan broke {rep['before']} rule(s). The agent sent them back to the AI "
                  f"once: {rep['after']} after the fix, so it {outcome}.)")
            if rep.get("relaxed_built_in_code"):
                print("  (The AI's relaxed option still broke a rule, so the agent built it in code instead.)")
    c = result["cost"]
    print(f"\nCost: {c['total_ms'] / 1000:.1f}s, {c['tokens_total']} tokens "
          f"({c['llm_calls']} model calls, {c['tool_calls']} tool calls)")
    print(f"Log:  {result['log_path']}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # non-Latin place names on Windows consoles
    load_dotenv()
    p = argparse.ArgumentParser(description="Weather-aware city itinerary planner")
    p.add_argument("--city", required=True)
    p.add_argument("--days", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--interests", default="sightseeing",
                   help="comma-separated, e.g. history,food,parks")
    p.add_argument("--start", default=(date.today() + timedelta(days=1)).isoformat(),
                   help="YYYY-MM-DD, within the next 14 days (default: tomorrow)")
    args = p.parse_args()
    ensure_api_key()  # first run: asks once (hidden) and saves to .env

    interests = [i.strip() for i in args.interests.split(",") if i.strip()]
    result = run(args.city, args.days, interests, args.start, GeminiClient())
    print_result(result)
    sys.exit(0 if result["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
