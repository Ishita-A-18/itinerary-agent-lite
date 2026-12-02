"""Plan a trip from the command line.

    python main.py --city Jaipur --days 2 --interests history,food
"""
import argparse
import sys
from datetime import date, timedelta

from itinerary.agent import run
from itinerary.env import load_dotenv
from itinerary.llm import GeminiClient


def print_result(result):
    print()
    if result["status"] in ("crashed", "failed"):
        print(f"[{result['status'].upper()}] {result.get('error') or result.get('reason')}")
    else:
        print(f"Itinerary for {result['location']}\n")
        for day in result["days"]:
            print(f"== {day['date']}  (rain chance {day['rain_prob']}%, "
                  f"{day['temp_c'][0]}-{day['temp_c'][1]} C)")
            for i, s in enumerate(day["stops"], 1):
                tag = "outdoor" if s["outdoor"] else "indoor"
                print(f"  {i}. {s['name']}  [{s['category']}, {tag}]  - {s['reason']}")
                if s["osm_url"]:
                    print(f"     {s['osm_url']}")
            print()
        if result.get("notes"):
            print(f"Notes: {result['notes']}\n")
        if result["violations"]:
            print("CHECK FAILED:")
            for v in result["violations"]:
                print(f"  - {v}")
        else:
            print("CHECK PASSED: all outcome rules hold.")
    c = result["cost"]
    print(f"\nCost: {c['total_ms'] / 1000:.1f}s, {c['tokens_total']} tokens "
          f"({c['llm_calls']} model calls, {c['tool_calls']} tool calls)")
    print(f"Log:  {result['log_path']}")


def main():
    load_dotenv()
    p = argparse.ArgumentParser(description="Weather-aware city itinerary planner")
    p.add_argument("--city", required=True)
    p.add_argument("--days", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--interests", default="sightseeing",
                   help="comma-separated, e.g. history,food,parks")
    p.add_argument("--start", default=(date.today() + timedelta(days=1)).isoformat(),
                   help="YYYY-MM-DD, within the next 14 days (default: tomorrow)")
    args = p.parse_args()

    interests = [i.strip() for i in args.interests.split(",") if i.strip()]
    result = run(args.city, args.days, interests, args.start, GeminiClient())
    print_result(result)
    sys.exit(0 if result["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
