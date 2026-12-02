"""The agent: input -> plan -> retrieval -> reasoning -> check -> output.

Steps (each one is logged):
  1. plan        (LLM)  map free-text interests to place categories
  2. geocode     (tool) city -> coordinates
  3. weather  }  (tools, run in parallel: independent of each other)
     places   }
  4. itinerary   (LLM)  assign retrieved places to days, respecting weather
  5. check       (code) verify the outcome rules
  6. output
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from . import tools
from .checker import MAX_KM, RAIN_LIMIT, check
from .logger import RunLogger

PLAN_SYSTEM = (
    "You plan city itineraries. Map the traveller's interests to place categories. "
    "Choose 2 to 5 categories ONLY from the allowed list. Reply as JSON: "
    '{"categories": [...], "reasoning": "one or two sentences"}'
)

ITINERARY_SYSTEM = (
    "You build day-by-day city itineraries from a list of real places. Rules:\n"
    "1. Use ONLY place_ids from the provided list. Never invent places.\n"
    f"2. Places marked outdoor=yes may only go on days whose rain chance is below {RAIN_LIMIT}%.\n"
    f"3. All stops on the same day must be within {MAX_KM:.0f} km of each other.\n"
    "4. Never use the same place twice.\n"
    "5. 3 to 5 stops per day, in a sensible visiting order. Include one entry per date given.\n"
    "Reply as JSON: "
    '{"days": [{"date": "YYYY-MM-DD", "stops": [{"place_id": "node/123", "reason": "short"}]}], '
    '"notes": "anything the traveller should know"}'
)

MAX_PLACES_PER_CATEGORY_FOR_LLM = 15
FALLBACK_CATEGORIES = ["attraction", "museum", "park"]


def _dates(start, days):
    d0 = date.fromisoformat(start)
    return [(d0 + timedelta(days=i)).isoformat() for i in range(days)]


def _places_for_prompt(places):
    """Compact, token-cheap list: notable places first, capped per category."""
    by_cat = {}
    for p in sorted(places, key=lambda p: not p["notable"]):
        by_cat.setdefault(p["category"], [])
        if len(by_cat[p["category"]]) < MAX_PLACES_PER_CATEGORY_FOR_LLM:
            by_cat[p["category"]].append(p)
    lines = []
    for cat, ps in by_cat.items():
        for p in ps:
            lines.append(f'{p["id"]} | {p["name"]} | {cat} | outdoor={"yes" if p["outdoor"] else "no"} '
                         f'| {p["lat"]},{p["lon"]}')
    return lines


def run(city, days, interests, start_date, llm, log_dir="logs"):
    log = RunLogger(log_dir)
    request = {"city": city, "days": days, "interests": interests, "start_date": start_date}
    log.log("input", request=request)
    try:
        result = _run(request, llm, log)
    except Exception as exc:  # a crash still produces a complete, readable log
        log.error(exc)
        result = {"status": "crashed", "error": f"{type(exc).__name__}: {exc}"}
    result["log_path"] = log.path
    result["cost"] = log.summary()
    log.log("final_output", output=result)
    return result


def _run(request, llm, log):
    city, days, interests, start = (request["city"], request["days"],
                                    request["interests"], request["start_date"])
    dates = _dates(start, days)

    # 1. Plan
    plan = log.llm("plan", llm, PLAN_SYSTEM,
                   f"City: {city}\nDays: {days}\nInterests: {', '.join(interests)}\n"
                   f"Allowed categories: {', '.join(tools.CATEGORIES)}")
    categories = [c for c in plan.get("categories", []) if c in tools.CATEGORIES]
    if not categories:
        categories = FALLBACK_CATEGORIES
    log.log("plan", categories=categories, reasoning=plan.get("reasoning"),
            steps=["geocode", "get_weather + find_places (parallel)", "build itinerary", "check"])

    # 2. Geocode
    candidates = log.tool("geocode", tools.geocode, city=city)
    if not candidates:
        return {"status": "failed", "reason": f"could not find a place called {city!r}"}
    loc = candidates[0]
    log.log("decision", what="location", chosen=loc["display_name"],
            why="highest-ranked Nominatim result", alternatives=len(candidates) - 1)

    # 3. Weather and places in parallel
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_weather = pool.submit(log.tool, "get_weather", tools.get_weather,
                                lat=loc["lat"], lon=loc["lon"], start_date=dates[0], end_date=dates[-1])
        f_places = pool.submit(log.tool, "find_places", tools.find_places,
                               lat=loc["lat"], lon=loc["lon"], categories=categories)
        weather = f_weather.result()
        places = f_places.result()

    if not places:
        return {"status": "failed", "reason": "no places found for those interests",
                "location": loc["display_name"]}

    places_by_id = {p["id"]: p for p in places}
    weather_by_date = {w["date"]: w for w in weather}

    # 4. Build itinerary
    weather_lines = [f'{w["date"]}: rain chance {w["rain_prob"]}%, {w["tmin_c"]}-{w["tmax_c"]} C'
                     for w in weather]
    prompt = (f"City: {loc['display_name']}\nInterests: {', '.join(interests)}\n"
              f"Dates: {', '.join(dates)}\n\nForecast:\n" + "\n".join(weather_lines) +
              "\n\nPlaces (place_id | name | category | outdoor | lat,lon):\n" +
              "\n".join(_places_for_prompt(places)))
    plan_out = log.llm("itinerary", llm, ITINERARY_SYSTEM, prompt)
    itin_days = plan_out.get("days", [])

    # 5. Check
    violations = check(itin_days, places_by_id, weather_by_date, dates)
    log.log("check", passed=not violations, violations=violations)

    # 6. Output, with evidence for every stop
    out_days = []
    for d in itin_days:
        w = weather_by_date.get(d.get("date"), {})
        stops = []
        for s in d.get("stops", []):
            p = places_by_id.get(s.get("place_id"))
            stops.append({
                "place_id": s.get("place_id"),
                "name": p["name"] if p else "(unknown place)",
                "category": p["category"] if p else None,
                "outdoor": p["outdoor"] if p else None,
                "osm_url": f'https://www.openstreetmap.org/{s.get("place_id")}' if p else None,
                "reason": s.get("reason"),
            })
        out_days.append({"date": d.get("date"), "rain_prob": w.get("rain_prob"),
                         "temp_c": [w.get("tmin_c"), w.get("tmax_c")], "stops": stops})

    return {
        "status": "ok" if not violations else "violations",
        "location": loc["display_name"],
        "days": out_days,
        "notes": plan_out.get("notes"),
        "violations": violations,
    }
