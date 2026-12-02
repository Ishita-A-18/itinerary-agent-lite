"""The outcome check, done in code (never by the model).

Outcome: every stop is a real OpenStreetMap place we retrieved, outdoor stops
only fall on days with rain chance below RAIN_LIMIT, each day's stops are at
most MAX_KM apart, no place repeats, and there is one entry per requested date.
"""
from itertools import combinations

from .tools import distance_km

RAIN_LIMIT = 40  # percent
MAX_KM = 15.0


def check(days, places_by_id, weather_by_date, expected_dates,
          rain_limit=RAIN_LIMIT, max_km=MAX_KM):
    violations = []

    got_dates = [d.get("date") for d in days]
    if got_dates != list(expected_dates):
        violations.append(f"dates {got_dates} != requested {list(expected_dates)}")

    seen = {}
    for day in days:
        date = day.get("date")
        stops = day.get("stops") or []
        if not stops:
            violations.append(f"{date}: no stops")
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
