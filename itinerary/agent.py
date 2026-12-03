"""The agent: input -> plan -> retrieval -> reasoning -> check -> output.

Steps (each one is logged):
  1. plan        (LLM)  map free-text interests to place categories
  2. geocode     (tool) city -> coordinates
  3. weather  }  (tools, run in parallel: independent of each other)
     places   }
  4. mode        (code) normal, or sparse if too few usable places to fill the days
  5. itinerary   (LLM)  assign retrieved places to days, respecting weather;
                        in sparse mode, the relaxed option (the ideal day(s)
                        option is built in code by exact search)
  6. check       (code) verify the outcome rules for every option
  7. output      places to visit, time required, then the option(s)
"""
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from datetime import date, timedelta

from . import places_cache, tools
from .checker import MAX_KM, MAX_STOPS_PER_DAY, RAIN_LIMIT, check, check_compact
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
    f"5. Aim for 3 stops per day and never more than {MAX_STOPS_PER_DAY}, in a sensible visiting "
    "order. Include one entry per date given.\n"
    "Reply as JSON: "
    '{"days": [{"date": "YYYY-MM-DD", "stops": [{"place_id": "node/123", "reason": "short"}]}], '
    '"notes": "anything the traveller should know"}'
)

SPARSE_SYSTEM = (
    "You build city itineraries from a short list of real places: there are too few to fill "
    "every day at a normal pace. Rules:\n"
    "1. Use ONLY place_ids from the provided list. Never invent places.\n"
    f"2. Places marked outdoor=yes may only go on days whose rain chance is below {RAIN_LIMIT}%.\n"
    f"3. All stops on the same day must be within {MAX_KM:.0f} km of each other.\n"
    "4. Never use the same place twice.\n"
    f"5. At most {MAX_STOPS_PER_DAY} stops on any day.\n"
    "Plan a relaxed trip: one entry per date given, spreading the places so the trip is unhurried; "
    "1-2 stops on a day is fine. Give every place a short reason.\n"
    "Reply as JSON: "
    '{"relaxed": {"days": [{"date": "YYYY-MM-DD", "stops": [{"place_id": "node/123", "reason": "short"}]}]}, '
    '"notes": "anything the traveller should know"}'
)

MAX_PLACES_PER_CATEGORY_FOR_LLM = 15
FALLBACK_CATEGORIES = ["attraction", "museum", "park"]

# Phase 2 feature: sparse-data mode. Phase 1 asked for a full plan whatever
# was usable: batch 1's Springfield run (20261202-230308) found 29 places, all
# outdoors on an 81%-rain day, and got back no days at all. With fewer usable
# places than MIN_STOPS_PER_DAY per day we offer two options instead.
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
# Rotating servers matters more than waiting: in batch 1, 7 of the 13 crashes
# were the main server refusing in about 0.2 s.
PLACES_ATTEMPTS = [(0, 0), (1, 2), (0, 10), (2, 0)]
# Successful queries took up to 137 s in batch 1 and 147 s in batch 2, so one
# attempt gets up to 150 s. The deadline caps the whole retry loop: each attempt
# only gets the time left, and none starts with less than PLACES_MIN_ATTEMPT_S.
PLACES_TIMEOUT_S = 150
PLACES_DEADLINE_S = 330
PLACES_MIN_ATTEMPT_S = 30


class RetrievalError(RuntimeError):
    pass


# Rain fallback. Batch 2's Reykjavik run (20261202-233203) found only outdoor
# places, with rain on both days, and ended `failed`. Now the agent searches
# indoor categories instead and says so in the output and the log.
INDOOR_CATEGORIES = [c for c, spec in tools.CATEGORIES.items() if not spec["outdoor"]]


def one_entry_per_date(days, dates):
    """Exactly one entry per requested date, in order. Batch 2's Cairo run
    (20261202-234514) had 1 usable place for 2 days; the model returned the
    relaxed option with only the day it used, and the check failed on the
    missing date. A missing date is added as a free day (the checker still
    decides whether a free day is allowed); dates not requested are dropped
    and caught by the checker as before."""
    by_date = {}
    for d in days:
        by_date.setdefault(d.get("date"), d)
    added = [d for d in dates if d not in by_date]
    fixed = [by_date.get(d, {"date": d, "stops": []}) for d in dates]
    extra = [d for k, d in by_date.items() if k not in dates]
    return fixed + extra, added


def build_compact(usable, weather_by_date, dates):
    """The 'ideal day(s)' option, built in code. Batches 2 and 3 asked the model
    for it, and it broke the rules in 3 runs (Cairo, Rishikesh, Goa: a place
    left out, or two stops 15.4 km apart), even after a repair round.

    Sparse mode has fewer than MIN_STOPS_PER_DAY places per day (at most 8), so an
    exact search is cheap: the fewest places left out, then the fewest days, then
    the driest dates. Every day keeps the checker's rules: outdoor stops only on
    dry days, stops at most MAX_KM apart, at most MAX_STOPS_PER_DAY.

    Returns (days, left_out). left_out is empty unless no grouping can fit a place
    (e.g. an outdoor place when every day is rainy, or 3 places far apart for 2 days)."""
    rain = {d: (weather_by_date.get(d) or {}).get("rain_prob") for d in dates}
    dry = {d: rain[d] is not None and rain[d] < RAIN_LIMIT for d in dates}
    order = sorted(usable, key=lambda p: not p["outdoor"])  # most constrained first

    def fits(p, date, group):
        return ((not p["outdoor"] or dry[date]) and len(group) < MAX_STOPS_PER_DAY
                and all(tools.distance_km(p["lat"], p["lon"], q["lat"], q["lon"]) <= MAX_KM for q in group))

    def search(combo, skips):
        groups = {d: [] for d in combo}
        left = []

        def dfs(i, skips_left):
            if i == len(order):
                return all(groups.values())
            p = order[i]
            for d in combo:
                if fits(p, d, groups[d]):
                    groups[d].append(p)
                    if dfs(i + 1, skips_left):
                        return True
                    groups[d].pop()
            if skips_left:
                left.append(p)
                if dfs(i + 1, skips_left - 1):
                    return True
                left.pop()
            return False
        return (groups, left) if dfs(0, skips) else None

    for skips in range(len(order) + 1):
        for k in range(1, len(dates) + 1):
            for combo in sorted(combinations(dates, k),
                                key=lambda c: (sum(100 if rain[d] is None else rain[d] for d in c), c)):
                found = search(combo, skips)
                if found:
                    groups, left = found
                    return [{"date": d, "stops": _visit_order(groups[d])} for d in sorted(combo)], left
    return [], list(usable)


def build_relaxed(usable, weather_by_date, dates):
    """Code-built relaxed option: every place spread over ALL requested dates,
    keeping every rule, as evenly as possible. Used only when the model's
    relaxed option still breaks a rule after the repair round: in development,
    Rishikesh had one park 19-24 km from the other places, and the model put it
    with them twice.

    Exact search (at most 8 places): fewest places left out, then the smallest
    busiest day. Every date gets a stop if there are at least as many places as
    dates. Returns (days, left_out)."""
    rain = {d: (weather_by_date.get(d) or {}).get("rain_prob") for d in dates}
    dry = {d: rain[d] is not None and rain[d] < RAIN_LIMIT for d in dates}
    order = sorted(usable, key=lambda p: not p["outdoor"])
    need_all_days = len(usable) >= len(dates)

    def fits(p, d, group):
        return ((not p["outdoor"] or dry[d]) and len(group) < MAX_STOPS_PER_DAY
                and all(tools.distance_km(p["lat"], p["lon"], q["lat"], q["lon"]) <= MAX_KM for q in group))

    def search(skips, cap):
        groups = {d: [] for d in dates}
        left = []

        def dfs(i, skips_left):
            if i == len(order):
                return not need_all_days or all(groups.values())
            p = order[i]
            for d in dates:
                if len(groups[d]) < cap and fits(p, d, groups[d]):
                    groups[d].append(p)
                    if dfs(i + 1, skips_left):
                        return True
                    groups[d].pop()
            if skips_left:
                left.append(p)
                if dfs(i + 1, skips_left - 1):
                    return True
                left.pop()
            return False
        return (groups, left) if dfs(0, skips) else None

    for skips in range(len(order) + 1):
        for cap in range(1, MAX_STOPS_PER_DAY + 1):
            found = search(skips, cap)
            if found:
                groups, left = found
                return [{"date": d, "stops": _visit_order(groups[d]) if groups[d] else []} for d in dates], left
    return [{"date": d, "stops": []} for d in dates], list(usable)


def _visit_order(group):
    """Nearest-neighbour order, starting from the westernmost stop."""
    rest = sorted(group, key=lambda p: p["lon"])
    route = [rest.pop(0)]
    while rest:
        last = route[-1]
        nxt = min(rest, key=lambda p: tools.distance_km(last["lat"], last["lon"], p["lat"], p["lon"]))
        rest.remove(nxt)
        route.append(nxt)
    return route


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
            places = log.tool("find_places", tools.find_places, lat=lat, lon=lon,
                              categories=categories, endpoint=endpoint,
                              timeout=round(min(PLACES_TIMEOUT_S, left)))
        except Exception as exc:
            if not tools.is_retryable(exc):
                raise
            errors.append(f"attempt {n} ({endpoint.split('/')[2]}): {type(exc).__name__}: {exc}"[:200])
            log.log("decision", what="find_places retry",
                    chosen="try again" if n < len(PLACES_ATTEMPTS) else "give up",
                    why=f"retryable error: {type(exc).__name__}", alternatives=0)
        else:
            try:
                places_cache.save(lat, lon, categories, places, source=endpoint.split("/")[2])
            except OSError as exc:  # a full disk must not fail a successful run
                log.log("decision", what="save places", chosen="not saved", why=str(exc), alternatives=0)
            return places
    raise RetrievalError("places service unavailable after "
                         f"{len(errors)} attempts: " + " | ".join(errors))


def _find_places(log, lat, lon, categories, sources):
    """Live places, or saved places if every Overpass server is down.
    Appends where the places came from to `sources` (shown to the traveller)."""
    try:
        places = _find_places_with_retry(log, lat, lon, categories)
    except RetrievalError as exc:
        saved = places_cache.load(lat, lon, categories)
        if not saved:
            log.log("decision", what="places source", chosen="none: fail the run",
                    why="the places service is down and no saved places exist for this location",
                    alternatives=0)
            raise
        log.log("decision", what="places source",
                chosen=f"saved places (fetched {saved['fetched'][:10]})",
                why=f"the places service is down ({str(exc)[:120]}...); using {len(saved['places'])} "
                    f"places saved from an earlier successful search for {saved['categories']}"
                    + (f"; not saved, so left out: {saved['missing']}" if saved["missing"] else ""),
                alternatives=0, saved_places=saved["places"])
        sources.append({"live": False, "fetched": saved["fetched"],
                        "categories": saved["categories"], "missing": saved["missing"]})
        return saved["places"]
    sources.append({"live": True, "categories": categories})
    return places


# Open-Meteo answers in under 1 s when healthy, but like Overpass it is a free
# shared service: one 503 would otherwise crash the run.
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


def choose_location(candidates):
    """Pick the populated place (city or town) Nominatim rates most important;
    if there is none, keep Nominatim's first result. Batch 2: 'Cairo' came back
    with Cairo, Illinois first (importance 0.495) and Cairo, Egypt (a city,
    0.752) third. Plain highest importance would be wrong for 'Leh': Leh, India
    (a city, 0.496) against Leh, Hungary (a boundary, 0.538)."""
    places = [c for c in candidates if c.get("class") == "place" and c.get("type") in ("city", "town")]
    if not places:
        return candidates[0], "highest-ranked Nominatim result (no city or town among the candidates)"
    best = max(places, key=lambda c: c.get("importance") or 0)
    if best is candidates[0]:
        return best, "highest-ranked Nominatim result, and the most important city/town"
    return best, (f"most important city/town among the candidates (importance {best.get('importance')}); "
                  f"Nominatim's first result was {candidates[0]['display_name']!r}")


def other_matches(candidates, chosen=None):
    """Cities or towns with the same name in another country than the chosen one.
    'Cairo' resolves to Cairo, Illinois (batch 1 and batch 2), and the checker can
    only test the plan against the place chosen, so the output says so."""
    top = chosen or candidates[0]
    return [c["display_name"] for c in candidates if c is not top
            and _country(c) != _country(top)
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
    loc, why = choose_location(candidates)
    also = other_matches(candidates, loc)
    log.log("decision", what="location", chosen=loc["display_name"],
            why=why + (f"; other countries also have a place with this name: {also}" if also else ""),
            alternatives=len(candidates) - 1)

    # 3. Weather and places in parallel
    sources = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_weather = pool.submit(_get_weather_with_retry, log, loc["lat"], loc["lon"],
                                dates[0], dates[-1])
        f_places = pool.submit(_find_places, log, loc["lat"], loc["lon"], categories, sources)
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
    rain_fallback = False
    if not usable:
        indoor = [c for c in INDOOR_CATEGORIES if c not in categories]
        log.log("decision", what="rain fallback", chosen=f"search indoor places: {indoor}",
                why=f"all {len(places)} places found are outdoors and every requested day has "
                    f"a {RAIN_LIMIT}%+ rain chance", alternatives=1)
        try:
            extra = _find_places(log, loc["lat"], loc["lon"], indoor, sources) if indoor else []
        except RetrievalError as exc:
            return {"status": "failed", "reason": str(exc), "location": loc["display_name"]}
        places = places + [p for p in extra if p["id"] not in places_by_id]  # new list: never mutate tool output
        places_by_id = {p["id"]: p for p in places}
        usable, skipped = usable_places(places, weather_by_date, dates)
        rain_fallback = bool(usable)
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
    step, system = ("itinerary_sparse", SPARSE_SYSTEM) if sparse else ("itinerary", ITINERARY_SYSTEM)

    compact_ids = []
    if sparse:
        compact_days, left_out = build_compact(usable, weather_by_date, dates)
        compact_ids = [p["id"] for d in compact_days for p in d["stops"]]
        log.log("decision", what="ideal day(s)",
                chosen=[{"date": d["date"], "stops": [p["name"] for p in d["stops"]]} for d in compact_days],
                why="built in code by exact search: fewest places left out, then fewest days, then driest dates"
                    + (f"; cannot fit within the rules: {[p['name'] for p in left_out]}" if left_out else
                       "; every usable place fits"),
                alternatives=len(dates))
        compact_title = ("Ideal day(s): every place, as few days as possible" if not left_out else
                         f"Ideal day(s): {len(compact_ids)} of {len(usable)} places, as few days as possible "
                         f"(left out, no rule-keeping day fits: {', '.join(p['name'] for p in left_out)})")

    def build_options(out):
        if sparse:
            reasons = {s.get("place_id"): s.get("reason") for d in (out.get("relaxed") or {}).get("days", [])
                       for s in d.get("stops") or []}
            return [
                {"key": "relaxed", "title": f"Relaxed: {len(usable)} places spread over {days} day(s)",
                 "days": (out.get("relaxed") or {}).get("days", [])},
                {"key": "compact", "title": compact_title,
                 "days": [{"date": d["date"], "stops": [
                     {"place_id": p["id"], "reason": reasons.get(p["id"]) or
                      (f"{p['category']}, outdoor: on a dry day" if p["outdoor"] else f"{p['category']}, indoor")}
                     for p in d["stops"]]} for d in compact_days]},
            ]
        return [{"key": "plan", "title": "Day-by-day plan", "days": out.get("days", [])}]

    # 6. Check every option in code
    def check_options(options, attempt):
        if sparse:
            relaxed = options[0]
            relaxed["days"], added = one_entry_per_date(relaxed["days"], dates)
            if added:
                log.log("decision", what="relaxed option dates", chosen=f"add free day(s): {added}",
                        why="the model left out requested date(s); the checker decides if a free day is allowed",
                        alternatives=0)
        violations = []
        for opt in options:
            if opt["key"] == "compact":
                # Still checked: the code-built option must pass the same rules.
                v = check_compact(opt["days"], places_by_id, weather_by_date, dates, compact_ids)
            else:
                # A relaxed plan may leave a day free only if there are fewer places than days.
                v = check(opt["days"], places_by_id, weather_by_date, dates,
                          allow_empty_days=sparse and len(usable) < days)
            opt["violations"] = v
            violations += [f"[{opt['key']}] {x}" for x in v] if sparse else v
        log.log("check", passed=not violations, violations=violations, attempt=attempt)
        return violations

    out = log.llm(step, llm, system, prompt)
    options = build_options(out)
    violations = check_options(options, attempt=1)

    # 6b. Repair: if the check failed, send the violations back once and check
    # again. (Phase 1 returned the first plan's violations as they were.)
    repair = None
    if violations:
        keys = ("relaxed",) if sparse else ("days",)
        repair_prompt = (prompt + "\n\nYour previous answer:\n"
                         + json.dumps({k: out.get(k) for k in keys}, ensure_ascii=False)
                         + "\n\nThe code check found these problems:\n- "
                         + "\n- ".join(v for v in violations if not v.startswith("[compact]"))
                         + "\n\nReturn a corrected answer in the same JSON shape. Fix every problem "
                           "and keep to all the rules.")
        out2 = log.llm(step + "_repair", llm, system, repair_prompt)
        options2 = build_options(out2)
        violations2 = check_options(options2, attempt=2)
        use = len(violations2) <= len(violations)
        log.log("decision", what="repair", chosen="use repaired plan" if use else "keep first plan",
                why=f"{len(violations)} violation(s) before the repair, {len(violations2)} after",
                alternatives=1)
        repair = {"before": len(violations), "after": len(violations2), "used": use}
        if use:
            out, options, violations = out2, options2, violations2

    # 6c. Sparse mode only: if the model's relaxed option still breaks a rule
    # after the repair, build it in code instead (the same exact search as the
    # ideal day(s)), keeping the model's reasons for each stop.
    if sparse and any(v.startswith("[relaxed]") for v in violations):
        relaxed_days, relaxed_left = build_relaxed(usable, weather_by_date, dates)
        reasons = {s.get("place_id"): s.get("reason") for opt in options if opt["key"] == "relaxed"
                   for d in opt["days"] for s in d.get("stops") or []}
        before = [v for v in violations if v.startswith("[relaxed]")]
        options[0]["days"] = [{"date": d["date"], "stops": [
            {"place_id": p["id"], "reason": reasons.get(p["id"]) or
             (f"{p['category']}, outdoor: on a dry day" if p["outdoor"] else f"{p['category']}, indoor")}
            for p in d["stops"]]} for d in relaxed_days]
        if relaxed_left:
            options[0]["title"] += f" (left out, no rule-keeping day fits: {', '.join(p['name'] for p in relaxed_left)})"
        violations = check_options(options, attempt=3)
        log.log("decision", what="relaxed option", chosen="built in code",
                why=f"the model's relaxed option still broke {len(before)} rule(s) after the repair: {before}"
                    + (f"; cannot fit within the rules: {[p['name'] for p in relaxed_left]}" if relaxed_left else ""),
                alternatives=1)
        repair = dict(repair or {}, relaxed_built_in_code=True)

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
        "rain_fallback": rain_fallback,
        "repair": repair,
        "places_source": _source_summary(sources),
        "notes": out.get("notes"),
        "violations": violations,
    }


def _source_summary(sources):
    """None if every place search was live; otherwise when the saved places were fetched."""
    saved = [s for s in sources if not s["live"]]
    if not saved:
        return None
    return {"live": False, "fetched": min(s["fetched"] for s in saved),
            "missing": sorted({c for s in saved for c in s["missing"]})}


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
