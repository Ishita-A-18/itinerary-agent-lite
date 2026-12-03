"""Retrieval tools. All free, no API keys.

- geocode:      city name -> candidate locations (OpenStreetMap Nominatim)
- get_weather:  lat/lon + dates -> daily rain chance (Open-Meteo)
- find_places:  lat/lon + categories -> named places (OpenStreetMap Overpass)
- distance_km:  great-circle distance between two points (local maths)
"""
import math
import threading
import time

import requests

# Generic client name: Nominatim's policy asks for an identifying User-Agent,
# but we never put personal details (name, email) in outgoing requests.
USER_AGENT = "itinerary-agent-assessment/0.1"
HTTP_TIMEOUT = 40

# Each category: is it outdoors (weather-sensitive), the Overpass filters that
# fetch it, and a Python test that recognises it from an element's tags.
CATEGORIES = {
    "museum":     {"outdoor": False, "filters": ['["tourism"="museum"]'],
                   "match": lambda t: t.get("tourism") == "museum"},
    "art":        {"outdoor": False, "filters": ['["tourism"="gallery"]'],
                   "match": lambda t: t.get("tourism") == "gallery"},
    "history":    {"outdoor": True,
                   "filters": ['["historic"~"^(monument|castle|fort|memorial|archaeological_site|ruins|palace|city_gate)$"]'],
                   "match": lambda t: t.get("historic") in {"monument", "castle", "fort", "memorial",
                                                            "archaeological_site", "ruins", "palace", "city_gate"}},
    "religious":  {"outdoor": False, "filters": ['["amenity"="place_of_worship"]["wikidata"]'],
                   "match": lambda t: t.get("amenity") == "place_of_worship"},
    "park":       {"outdoor": True, "filters": ['["leisure"="park"]', '["leisure"="garden"]'],
                   "match": lambda t: t.get("leisure") in {"park", "garden"}},
    "nature":     {"outdoor": True, "filters": ['["leisure"="nature_reserve"]', '["natural"="peak"]', '["natural"="waterfall"]'],
                   "match": lambda t: t.get("leisure") == "nature_reserve" or t.get("natural") in {"peak", "waterfall"}},
    "viewpoint":  {"outdoor": True, "filters": ['["tourism"="viewpoint"]'],
                   "match": lambda t: t.get("tourism") == "viewpoint"},
    "attraction": {"outdoor": True, "filters": ['["tourism"="attraction"]'],
                   "match": lambda t: t.get("tourism") == "attraction"},
    "food":       {"outdoor": False, "filters": ['["amenity"="restaurant"]["cuisine"]', '["amenity"="cafe"]["cuisine"]'],
                   "match": lambda t: t.get("amenity") in {"restaurant", "cafe"}},
    "market":     {"outdoor": True, "filters": ['["amenity"="marketplace"]'],
                   "match": lambda t: t.get("amenity") == "marketplace"},
    "shopping":   {"outdoor": False, "filters": ['["shop"="mall"]', '["shop"="department_store"]'],
                   "match": lambda t: t.get("shop") in {"mall", "department_store"}},
    "zoo":        {"outdoor": True, "filters": ['["tourism"="zoo"]', '["tourism"="aquarium"]'],
                   "match": lambda t: t.get("tourism") in {"zoo", "aquarium"}},
}

_session = requests.Session()
_session.headers["User-Agent"] = USER_AGENT

# Nominatim allows at most 1 request per second per client.
_nominatim_lock = threading.Lock()
_nominatim_last = [0.0]


def geocode(city):
    with _nominatim_lock:
        wait = 1.0 - (time.time() - _nominatim_last[0])
        if wait > 0:
            time.sleep(wait)
        resp = _session.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": city, "format": "json", "limit": 5, "addressdetails": 0},
            timeout=HTTP_TIMEOUT,
        )
        _nominatim_last[0] = time.time()
    resp.raise_for_status()
    return [
        {
            "display_name": r.get("display_name"),
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
            "class": r.get("class"),
            "type": r.get("type"),
            "importance": r.get("importance"),
        }
        for r in resp.json()
    ]


def get_weather(lat, lon, start_date, end_date):
    """Daily forecast in the location's own timezone (timezone=auto)."""
    resp = _session.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "daily": "precipitation_probability_max,temperature_2m_max,temperature_2m_min,weather_code",
            "timezone": "auto",
            "start_date": start_date,
            "end_date": end_date,
        },
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()
    daily = resp.json()["daily"]
    return [
        {
            "date": d,
            "rain_prob": daily["precipitation_probability_max"][i],
            "tmax_c": daily["temperature_2m_max"][i],
            "tmin_c": daily["temperature_2m_min"][i],
            "weather_code": daily["weather_code"][i],
        }
        for i, d in enumerate(daily["time"])
    ]


# Overpass admits a query according to the memory it declares (512 MiB by
# default). Our results are small (at most 25 places per category), so we
# declare 64 MiB: a busy server is more likely to accept it. Tested on Paris
# with 5 categories (the densest input): 125 places, no runtime error.
OVERPASS_MAXSIZE = 64 * 1024 * 1024


class OverpassRuntimeError(RuntimeError):
    """Overpass answered 200 but stopped early (e.g. out of memory or time):
    the result may be partial, so it is treated like a busy server."""


def build_overpass_query(lat, lon, categories, radius_m, per_category):
    parts = [f"[out:json][timeout:90][maxsize:{OVERPASS_MAXSIZE}];"]
    for cat in categories:
        union = "".join(
            f'nwr{f}["name"](around:{radius_m},{lat},{lon});' for f in CATEGORIES[cat]["filters"]
        )
        parts.append(f"({union})->.{cat};.{cat} out center {per_category};")
    return "".join(parts)


def classify(tags, requested):
    for cat in requested:
        if CATEGORIES[cat]["match"](tags):
            return cat
    return None


# Public Overpass servers, tried in this order. The main one often answers
# 502/504 under load; the agent rotates to the next one (see agent.py).
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
RETRYABLE_STATUS = {429, 502, 503, 504}


def is_retryable(exc):
    """Server busy or unreachable: worth trying again. A 400 (bad query) is not."""
    if isinstance(exc, (requests.ConnectionError, requests.Timeout, OverpassRuntimeError)):
        return True
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code in RETRYABLE_STATUS
    return False


def find_places(lat, lon, categories, endpoint=OVERPASS_ENDPOINTS[0],
                radius_m=8000, per_category=25, timeout=150):
    query = build_overpass_query(lat, lon, categories, radius_m, per_category)
    resp = _session.post(endpoint, data={"data": query}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if "runtime error" in (data.get("remark") or ""):
        raise OverpassRuntimeError(data["remark"][:200])
    places = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        cat = classify(tags, categories)
        if cat is None or not tags.get("name"):
            continue
        plat = el.get("lat", el.get("center", {}).get("lat"))
        plon = el.get("lon", el.get("center", {}).get("lon"))
        if plat is None or plon is None:
            continue
        places.append({
            "id": f'{el["type"]}/{el["id"]}',
            "name": tags.get("name:en") or tags["name"],
            "category": cat,
            "outdoor": CATEGORIES[cat]["outdoor"],
            "lat": round(plat, 5),
            "lon": round(plon, 5),
            "notable": bool(tags.get("wikidata") or tags.get("wikipedia")),
        })
    return places


def distance_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))
