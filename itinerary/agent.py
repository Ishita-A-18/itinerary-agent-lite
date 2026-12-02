"""The agent: input -> plan -> retrieval -> reasoning -> check -> output.

Steps (each one is logged):
  1. plan        (LLM)  map free-text interests to place categories
  2. geocode     (tool) city -> coordinates
  3. weather  }  (tools, run in parallel: independent of each other)
     places   }
  4. mode        (code) normal, or sparse if too few usable places to fill the days
  5. itinerary   (LLM)  assign retrieved places to days, respecting weather;
                        in sparse mode, two options (relaxed / ideal day) in one call
  6. check       (code) verify the outcome rules for every option
  7. output      places to visit, time required, then the option(s)
"""
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from . import tools
from .checker import MAX_KM, RAIN_LIMIT, check, check_compact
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

SPARSE_SYSTEM = (
    "You build city itineraries from a short list of real places: there are too few to fill "
    "every day at a normal pace. Make TWO options from the same places. Rules for both:\n"
    "1. Use ONLY place_ids from the provided list. Never invent places.\n"
    f"2. Places marked outdoor=yes may only go on days whose rain chance is below {RAIN_LIMIT}%.\n"
    f"3. All stops on the same day must be within {MAX_KM:.0f} km of each other.\n"
    "4. Never use the same place twice within an option.\n"
    "Option \"relaxed\": one entry per date given, spreading the places so the trip is unhurried; "
    "1-2 stops on a day is fine.\n"
    "Option \"compact\": an ideal short trip that uses EVERY place, on as few days as possible, "
    "using only dates from the given list (pick the best-weather ones), in calendar order.\n"
    "Reply as JSON: "
    '{"relaxed": {"days": [{"date": "YYYY-MM-DD", "stops": [{"place_id": "node/123", "reason": "short"}]}]}, '
    '"compact": {"days": [...same shape...]}, "notes": "anything the traveller should know"}'
)

MAX_PLACES_PER_CATEGORY_FOR_LLM = 15
FALLBACK_CATEGORIES = ["attraction", "museum", "park"]

# Phase 2 feature: sparse-data mode. Batch 1's Leh run found 3 places for a
# 2-day trip, and the single-plan prompt produced an empty day 2. With fewer
# usable places than MIN_STOPS_PER_DAY per day we offer two options instead.
MIN_STOPS_PER_DAY = 3
# Rough visit time per category in hours, plus travel between stops. Used for
# the "time required" estimate, computed in code so it can be checked.
VISIT_HOURS = {"museum": 2.0, "art": 1.5, "history": 1.5, "religious": 1.0, "park": 1.0,
               "nature": 2.0, "viewpoint": 0.5, "attraction": 1.0, "food": 1.0,
               "market": 1.0, "shopping": 1.5, "zoo": 2.5}
TRAVEL_HOURS_BETWEEN_STOPS = 0.5
DAY_HOURS = 8.0


def visit_hours(place):
    return VISIT_HOURS.get(place["category"], 1.0)


def hours_for(places):
    """Visiting time for a set of stops, plus travel between consecutive ones."""
    if not places:
        return 0.0
    return sum(visit_hours(p) for p in places) + TRAVEL_HOURS_BETWEEN_STOPS * (len(places) - 1)


def usable_places(places, weather_by_date, dates):
    """Places that can go on at least one requested day: indoor ones always,
    outdoor ones only if some day is dry enough. Returns (usable, skipped)."""
    dry = any((weather_by_date.get(d, {}).get("rain_prob") is not None
               and weather_by_date[d]["rain_prob"] < RAIN_LIMIT) for d in dates)
    usable = [p for p in places if not p["outdoor"] or dry]
    skipped = [p for p in places if p["outdoor"] and not dry]
    return usable, skipped

# find_places retry plan: (endpoint index, seconds to wait before the attempt).
# Rotating servers matters more than waiting: the batch logs show the main
# server refusing instantly (502 in ~180 ms) for minutes at a time.
PLACES_ATTEMPTS = [(0, 0), (1, 2), (0, 10), (2, 0)]
# Successful queries in batch 1 took 61-113 s, so one attempt gets up to 150 s
# (a first version used 100 s and cut off slow-but-working queries: Istanbul
# run 20261202-122657). The deadline caps the whole retry loop: each attempt
# only gets the time left, and none starts with less than PLACES_MIN_ATTEMPT_S.
PLACES_TIMEOUT_S = 150
PLACES_DEADLINE_S = 330
PLACES_MIN_ATTEMPT_S = 30


class RetrievalError(RuntimeError):
    pass


def _find_places_with_retry(log, lat, lon, categories):
    start = time.monotonic()
    errors = []
    for n, (ep_idx, wait) in enumerate(PLACES_ATTEMPTS, 1):
        left = PLACES_DEADLINE_S - (time.monotonic() - start) - wait
        if left < PLACES_MIN_ATTEMPT_S:
            log.log("decision", what="find_places retry", chosen="give up",
                    why=f"only {max(left, 0):.0f}s left of the {PLACES_DEADLINE_S}s budget", alternatives=0)
            break
        endpoint = tools.OVERPASS_ENDPOINTS[ep_idx]
        if wait:
            time.sleep(wait)
        try:
            return log.tool("find_places", tools.find_places, lat=lat, lon=lon,
                            categories=categories, endpoint=endpoint,
                            timeout=round(min(PLACES_TIMEOUT_S, left)))
        except Exception as exc:
            if not tools.is_retryable(exc):
                raise
            errors.append(f"attempt {n} ({endpoint.split('/')[2]}): {type(exc).__name__}: {exc}"[:200])
            log.log("decision", what="find_places retry",
                    chosen="try again" if n < len(PLACES_ATTEMPTS) else "give up",
                    why=f"retryable error: {type(exc).__name__}", alternatives=0)
    raise RetrievalError("places service unavailable after "
                         f"{len(errors)} attempts: " + " | ".join(errors))


# Open-Meteo answers in under 1 s when healthy. Batch 2's Cherrapunji run
# (20261202-130702) crashed on a single 503 because this call had no retry.
WEATHER_WAITS = [0, 2, 5]


def _get_weather_with_retry(log, lat, lon, start_date, end_date):
    errors = []
    for n, wait in enumerate(WEATHER_WAITS, 1):
        if wait:
            time.sleep(wait)
        try:
            return log.tool("get_weather", tools.get_weather, lat=lat, lon=lon,
                            start_date=start_date, end_date=end_date)
        except Exception as exc:
            if not tools.is_retryable(exc):
                raise
            errors.append(f"attempt {n}: {type(exc).__name__}: {exc}"[:200])
            log.log("decision", what="get_weather retry",
                    chosen="try again" if n < len(WEATHER_WAITS) else "give up",
                    why=f"retryable error: {type(exc).__name__}", alternatives=0)
    raise RetrievalError("weather service unavailable after "
                         f"{len(errors)} attempts: " + " | ".join(errors))


def _country(c):
    return c["display_name"].rsplit(",", 1)[-1].strip()


def other_matches(candidates):
    """Cities or towns with the same name in another country than the chosen one.
    Batch 2: 'Cairo' resolved to Cairo, Illinois, and the run still passed every
    check, because the checker can only test the plan against the place chosen."""
    top = candidates[0]
    return [c["display_name"] for c in candidates[1:]
            if _country(c) != _country(top)
            and (c.get("type") in ("city", "town") or c.get("class") == "boundary")]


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
    also = other_matches(candidates)
    log.log("decision", what="location", chosen=loc["display_name"],
            why="highest-ranked Nominatim result"
                + (f"; other countries also have a place with this name: {also}" if also else ""),
            alternatives=len(candidates) - 1)

    # 3. Weather and places in parallel
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_weather = pool.submit(_get_weather_with_retry, log, loc["lat"], loc["lon"],
                                dates[0], dates[-1])
        f_places = pool.submit(_find_places_with_retry, log, loc["lat"], loc["lon"], categories)
        try:
            weather = f_weather.result()
            places = f_places.result()
        except RetrievalError as exc:
            return {"status": "failed", "reason": str(exc), "location": loc["display_name"]}

    if not places:
        return {"status": "failed", "reason": "no places found for those interests",
                "location": loc["display_name"]}

    places_by_id = {p["id"]: p for p in places}
    weather_by_date = {w["date"]: w for w in weather}

    # 4. Decide the mode: normal, or sparse (too few places to fill the days)
    usable, skipped = usable_places(places, weather_by_date, dates)
    if not usable:
        return {"status": "failed", "location": loc["display_name"],
                "reason": "every place found is outdoors and it is rainy on all requested days"}
    needed = days * MIN_STOPS_PER_DAY
    sparse = len(usable) < needed
    log.log("decision", what="plan mode", chosen="sparse: two options" if sparse else "normal: one plan",
            why=f"{len(usable)} usable places for {days} day(s); a normal plan needs {needed}"
                + (f"; {len(skipped)} outdoor places skipped (rain on every day)" if skipped else ""),
            alternatives=1)

    # 5. Build the itinerary (one model call in either mode)
    weather_lines = [f'{w["date"]}: rain chance {w["rain_prob"]}%, {w["tmin_c"]}-{w["tmax_c"]} C'
                     for w in weather]
    prompt = (f"City: {loc['display_name']}\nInterests: {', '.join(interests)}\n"
              f"Dates: {', '.join(dates)}\n\nForecast:\n" + "\n".join(weather_lines) +
              "\n\nPlaces (place_id | name | category | outdoor | lat,lon):\n" +
              "\n".join(_places_for_prompt(usable)))
    if sparse:
        out = log.llm("itinerary_sparse", llm, SPARSE_SYSTEM, prompt)
        options = [
            {"key": "relaxed", "title": f"Relaxed: {len(usable)} places spread over {days} day(s)",
             "days": (out.get("relaxed") or {}).get("days", [])},
            {"key": "compact", "title": "Ideal day(s): every place, as few days as possible",
             "days": (out.get("compact") or {}).get("days", [])},
        ]
    else:
        out = log.llm("itinerary", llm, ITINERARY_SYSTEM, prompt)
        options = [{"key": "plan", "title": "Day-by-day plan", "days": out.get("days", [])}]

    # 6. Check every option in code
    violations = []
    for opt in options:
        if opt["key"] == "compact":
            v = check_compact(opt["days"], places_by_id, weather_by_date, dates,
                              [p["id"] for p in usable])
        else:
            # A relaxed plan may leave a day free only if there are fewer places than days.
            v = check(opt["days"], places_by_id, weather_by_date, dates,
                      allow_empty_days=sparse and len(usable) < days)
        opt["violations"] = v
        violations += [f"[{opt['key']}] {x}" for x in v] if sparse else v
    log.log("check", passed=not violations, violations=violations)

    # 7. Output: places to visit, time required, then the option(s)
    for opt in options:
        opt["days"] = [_day_out(d, places_by_id, weather_by_date) for d in opt["days"]]
    shown = usable if sparse else [places_by_id[s["place_id"]] for d in options[0]["days"]
                                   for s in d["stops"] if s["place_id"] in places_by_id]
    total = hours_for(shown)
    return {
        "status": "ok" if not violations else "violations",
        "location": loc["display_name"],
        "other_matches": also,
        "mode": "sparse" if sparse else "normal",
        "places": [{"place_id": p["id"], "name": p["name"], "category": p["category"],
                    "outdoor": p["outdoor"], "visit_hours": visit_hours(p),
                    "osm_url": f'https://www.openstreetmap.org/{p["id"]}'} for p in shown],
        "time_required": {"hours": total, "days": max(1, math.ceil(total / DAY_HOURS)),
                          "requested_days": days, "day_hours": DAY_HOURS},
        "options": options,
        "days": options[0]["days"],  # kept for callers that read a single plan
        "skipped": [p["name"] for p in skipped],
        "notes": out.get("notes"),
        "violations": violations,
    }


def _day_out(d, places_by_id, weather_by_date):
    """One day of an option, with evidence for every stop and estimated hours."""
    w = weather_by_date.get(d.get("date"), {})
    stops, known = [], []
    for s in d.get("stops") or []:
        p = places_by_id.get(s.get("place_id"))
        if p:
            known.append(p)
        stops.append({
            "place_id": s.get("place_id"),
            "name": p["name"] if p else "(unknown place)",
            "category": p["category"] if p else None,
            "outdoor": p["outdoor"] if p else None,
            "osm_url": f'https://www.openstreetmap.org/{s.get("place_id")}' if p else None,
            "reason": s.get("reason"),
        })
    return {"date": d.get("date"), "rain_prob": w.get("rain_prob"),
            "temp_c": [w.get("tmin_c"), w.get("tmax_c")], "stops": stops,
            "hours": hours_for(known)}
