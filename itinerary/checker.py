"""The outcome check, done in code (never by the model).

Outcome: every stop is a real OpenStreetMap place we retrieved, outdoor stops
only fall on days with rain chance below RAIN_LIMIT, each day's stops are at
most MAX_KM apart, no place repeats, no day has more than MAX_STOPS_PER_DAY
stops, and there is one entry per requested date.

Phase 2: when data is sparse the agent offers two options, and both are
checked: "relaxed" with check(..., allow_empty_days=...) and "compact"
(the ideal day or days) with check_compact.
"""
from itertools import combinations

from .tools import distance_km

RAIN_LIMIT = 40  # percent
MAX_KM = 15.0
# The prompts ask for at most this many stops a day; the check enforces it.
MAX_STOPS_PER_DAY = 5


def check(days, places_by_id, weather_by_date, expected_dates,
          rain_limit=RAIN_LIMIT, max_km=MAX_KM, allow_empty_days=False,
          max_stops=MAX_STOPS_PER_DAY):
    violations = []

    got_dates = [d.get("date") for d in days]
    if got_dates != list(expected_dates):
        violations.append(f"dates {got_dates} != requested {list(expected_dates)}")

    seen = {}
    for day in days:
        date = day.get("date")
        stops = day.get("stops") or []
        if not stops and not allow_empty_days:
            violations.append(f"{date}: no stops")
        if len(stops) > max_stops:
            violations.append(f"{date}: {len(stops)} stops (more than {max_stops})")
        coords = []
        for stop in stops:
            pid = stop.get("place_id")
            place = places_by_id.get(pid)
            if place is None:
                violations.append(f"{date}: place_id {pid!r} was not retrieved (invented?)")
                continue
            if pid in seen:
                violations.append(f"{date}: {place['name']} ({pid}) already used on {seen[pid]}")
            seen[pid] = date
            if place["outdoor"]:
                w = weather_by_date.get(date)
                if w is None or w.get("rain_prob") is None:
                    violations.append(f"{date}: outdoor stop {place['name']} but no forecast for that date")
                elif w["rain_prob"] >= rain_limit:
                    violations.append(f"{date}: outdoor stop {place['name']} with rain chance {w['rain_prob']}%")
            coords.append((place["name"], place["lat"], place["lon"]))
        for (n1, a1, o1), (n2, a2, o2) in combinations(coords, 2):
            km = distance_km(a1, o1, a2, o2)
            if km > max_km:
                violations.append(f"{date}: {n1} and {n2} are {km:.1f} km apart (> {max_km})")
    return violations


def check_compact(days, places_by_id, weather_by_date, requested_dates, required_ids, **kw):
    """The 'ideal day(s)' option for sparse data: every usable place, on as few
    days as needed. Its dates must be requested dates, in calendar order, and
    every day must have stops; the usual place/weather/distance rules apply."""
    got = [d.get("date") for d in days]
    violations = []
    if not got:
        violations.append("no days planned")
    if any(d not in requested_dates for d in got):
        violations.append(f"dates {got} are not all among requested {list(requested_dates)}")
    elif got != sorted(set(got)):
        violations.append(f"dates {got} are not unique and in order")
    violations += check(days, places_by_id, weather_by_date, got, **kw)
    used = {s.get("place_id") for d in days for s in d.get("stops") or []}
    missing = [places_by_id[p]["name"] for p in required_ids if p not in used]
    if missing:
        violations.append(f"places left out: {', '.join(missing)}")
    return violations
