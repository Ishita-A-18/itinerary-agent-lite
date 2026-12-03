"""End-to-end agent test with no network: tools and model are faked."""
import json

import pytest
import requests

from itinerary import agent, tools
from itinerary.llm import FakeLLM, parse_rate_limit

PLACES = [
    {"id": "node/1", "name": "Fort", "category": "history", "outdoor": True, "lat": 26.98, "lon": 75.85, "notable": True},
    {"id": "node/2", "name": "Museum", "category": "museum", "outdoor": False, "lat": 26.92, "lon": 75.82, "notable": False},
    {"id": "node/3", "name": "Garden", "category": "park", "outdoor": True, "lat": 26.93, "lon": 75.81, "notable": False},
]  # 3 places for a 1-day trip: enough for a normal plan (MIN_STOPS_PER_DAY = 3)


def http_error(status):
    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(f"{status} Server Error", response=resp)


@pytest.fixture
def fake_world(monkeypatch):
    monkeypatch.setattr(tools, "geocode", lambda city: [
        {"display_name": "Testville", "lat": 26.9, "lon": 75.8, "class": "place", "type": "city", "importance": 0.8}])
    monkeypatch.setattr(tools, "get_weather", lambda lat, lon, start_date, end_date: [
        {"date": "2030-01-01", "rain_prob": 5, "tmax_c": 25, "tmin_c": 12, "weather_code": 0}])
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)  # no real back-off waits in tests


def events(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def fake_llm(system, prompt):
    if system == agent.PLAN_SYSTEM:
        return {"categories": ["history", "museum", "not-a-category"], "reasoning": "test"}
    return {"days": [{"date": "2030-01-01", "stops": [
        {"place_id": "node/1", "reason": "fort"},
        {"place_id": "node/2", "reason": "museum"},
    ]}], "notes": ""}


def test_agent_runs_end_to_end_and_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "geocode", lambda city: [
        {"display_name": "Testville", "lat": 26.9, "lon": 75.8, "class": "place", "type": "city", "importance": 0.8}])
    monkeypatch.setattr(tools, "get_weather", lambda lat, lon, start_date, end_date: [
        {"date": "2030-01-01", "rain_prob": 5, "tmax_c": 25, "tmin_c": 12, "weather_code": 0}])
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: PLACES)

    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))

    assert result["status"] == "ok", result
    assert [s["name"] for s in result["days"][0]["stops"]] == ["Fort", "Museum"]

    events = [json.loads(l)["event"] for l in open(result["log_path"], encoding="utf-8")]
    assert events[0] == "input" and events[-1] == "final_output"
    for needed in ("plan", "tool_call", "llm_call", "check"):
        assert needed in events

    plan = next(json.loads(l) for l in open(result["log_path"], encoding="utf-8")
                if json.loads(l)["event"] == "plan")
    assert plan["categories"] == ["history", "museum"]  # unknown category dropped


def test_crash_is_logged_not_raised(tmp_path, monkeypatch):
    def boom(city):
        raise ConnectionError("network down")
    monkeypatch.setattr(tools, "geocode", boom)
    result = agent.run("X", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))
    assert result["status"] == "crashed"
    assert "network down" in open(result["log_path"], encoding="utf-8").read()


# --- Phase 2: Overpass errors crashed 13 of 22 batch-1 runs (no retry) --------

def test_places_502_is_retried_on_next_endpoint(tmp_path, monkeypatch, fake_world):
    calls = []

    def flaky(lat, lon, categories, endpoint, timeout=None):
        calls.append(endpoint)
        if len(calls) == 1:
            raise http_error(502)  # what the batch-1 logs showed, ~0.2 s after the request
        return PLACES

    monkeypatch.setattr(tools, "find_places", flaky)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))

    assert result["status"] == "ok", result
    assert calls == [tools.OVERPASS_ENDPOINTS[0], tools.OVERPASS_ENDPOINTS[1]]
    place_calls = [e for e in events(result["log_path"]) if e["event"] == "tool_call" and e["tool"] == "find_places"]
    assert [c["ok"] for c in place_calls] == [False, True]  # both attempts visible in the log


def test_places_all_attempts_fail_is_a_clean_failure(tmp_path, monkeypatch, fake_world):
    def down(lat, lon, categories, endpoint, timeout=None):
        raise http_error(504)

    monkeypatch.setattr(tools, "find_places", down)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))

    assert result["status"] == "failed"
    assert f"after {len(agent.PLACES_ATTEMPTS)} attempts" in result["reason"]
    assert not any(e["event"] == "error" for e in events(result["log_path"]))  # no traceback


def test_places_bad_request_is_not_retried(tmp_path, monkeypatch, fake_world):
    calls = []

    def bad_query(lat, lon, categories, endpoint, timeout=None):
        calls.append(endpoint)
        raise http_error(400)

    monkeypatch.setattr(tools, "find_places", bad_query)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))

    assert result["status"] == "crashed" and len(calls) == 1


# --- Phase 2: Gemini 429 on the daily free-tier quota was retried for 36 s ----

DAILY_429 = json.dumps({"error": {"code": 429, "message": "Quota exceeded", "details": [
    {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
     "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "48116s"}]}})


def test_parse_daily_quota_429():
    delay, quota_ids, message = parse_rate_limit(DAILY_429)
    assert delay == 48116.0
    assert quota_ids == ["GenerateRequestsPerDayPerProjectPerModel-FreeTier"]
    assert message == "Quota exceeded"


def test_parse_non_json_429():
    assert parse_rate_limit("<html>busy</html>")[0] is None


# --- Phase 2 feature: sparse data (too few usable places to fill the days)

LEH_PLACES = [
    {"id": "node/5361167922", "name": "View on Shey Palace", "category": "viewpoint", "outdoor": True,
     "lat": 33.99493, "lon": 77.69988, "notable": False},
    {"id": "node/1963046411", "name": "Stakna Gompa", "category": "religious", "outdoor": False,
     "lat": 34.00511, "lon": 77.68495, "notable": True},
    {"id": "way/186122436", "name": "Thiksey Gompa", "category": "religious", "outdoor": False,
     "lat": 34.05655, "lon": 77.66675, "notable": True},
]
LEH_WEATHER = [  # day 1 dry, day 2 snow
    {"date": "2030-01-01", "rain_prob": 2, "tmax_c": 7.5, "tmin_c": 0.3, "weather_code": 3},
    {"date": "2030-01-02", "rain_prob": 63, "tmax_c": 4.3, "tmin_c": -3.0, "weather_code": 85},
]


def stop(pid):
    return {"place_id": pid, "reason": "test"}


def leh_llm(relaxed_day2=("way/186122436",), compact_ids=None):
    compact_ids = compact_ids or [p["id"] for p in LEH_PLACES]

    def respond(system, prompt):
        if system == agent.PLAN_SYSTEM:
            return {"categories": ["viewpoint", "religious"], "reasoning": "test"}
        assert system == agent.SPARSE_SYSTEM, "sparse data must use the two-option prompt"
        return {
            "relaxed": {"days": [
                {"date": "2030-01-01", "stops": [stop("node/5361167922"), stop("node/1963046411")]},
                {"date": "2030-01-02", "stops": [stop(p) for p in relaxed_day2]}]},
            "compact": {"days": [{"date": "2030-01-01", "stops": [stop(p) for p in compact_ids]}]},
            "notes": "",
        }
    return FakeLLM(respond)


@pytest.fixture
def leh_world(monkeypatch):
    monkeypatch.setattr(tools, "geocode", lambda city: [
        {"display_name": "Leh, India", "lat": 34.16, "lon": 77.58, "class": "place", "type": "town", "importance": 0.5}])
    monkeypatch.setattr(tools, "get_weather", lambda lat, lon, start_date, end_date: LEH_WEATHER)
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: LEH_PLACES)


def test_sparse_data_gives_two_checked_options(tmp_path, leh_world):
    result = agent.run("Leh", 2, ["viewpoints", "monasteries"], "2030-01-01", leh_llm(), log_dir=str(tmp_path))

    assert result["status"] == "ok", result["violations"]
    assert result["mode"] == "sparse"
    assert [o["key"] for o in result["options"]] == ["relaxed", "compact"]
    relaxed, compact = result["options"]
    assert [len(d["stops"]) for d in relaxed["days"]] == [2, 1]   # no empty day any more
    assert [d["date"] for d in compact["days"]] == ["2030-01-01"]  # all 3 on the dry day
    # Time required, from the category table: 0.5 + 1 + 1 h visits + 2 x 0.5 h travel
    assert result["time_required"]["hours"] == 3.5 and result["time_required"]["days"] == 1
    assert [p["name"] for p in result["places"]] == [p["name"] for p in LEH_PLACES]

    mode = [e for e in events(result["log_path"]) if e["event"] == "decision" and e["what"] == "plan mode"]
    assert mode[0]["chosen"].startswith("sparse") and "3 usable places" in mode[0]["why"]


def test_ideal_days_are_built_in_code_and_ignore_a_bad_model_answer(tmp_path, leh_world):
    # The model used to write this option and left places out (Cairo, Rishikesh).
    llm = leh_llm(compact_ids=["node/1963046411"])  # a bad "compact" answer is ignored now
    result = agent.run("Leh", 2, ["viewpoints"], "2030-01-01", llm, log_dir=str(tmp_path))
    assert result["status"] == "ok", result["violations"]
    compact = result["options"][1]
    assert [d["date"] for d in compact["days"]] == ["2030-01-01"]  # the dry day; the viewpoint is outdoors
    assert sorted(s["place_id"] for s in compact["days"][0]["stops"]) == sorted(p["id"] for p in LEH_PLACES)
    built = [e for e in events(result["log_path"]) if e["event"] == "decision" and e["what"] == "ideal day(s)"]
    assert built and "every usable place fits" in built[0]["why"]


def _place(pid, lat, lon, outdoor=False):
    return {"id": pid, "name": pid, "category": "park" if outdoor else "museum", "outdoor": outdoor,
            "lat": lat, "lon": lon, "notable": False}


DRY2 = {"2030-01-01": {"rain_prob": 10}, "2030-01-02": {"rain_prob": 5}}
DATES2 = ["2030-01-01", "2030-01-02"]


def test_ideal_days_split_places_more_than_15_km_apart():
    # Goa, batch 3: the model put two places 15.4 km apart on one day.
    a, b = _place("node/1", 15.30, 74.00), _place("node/2", 15.30, 74.144)  # ~15.4 km
    days, left = agent.build_compact([a, b], DRY2, DATES2)
    assert left == [] and [len(d["stops"]) for d in days] == [1, 1]
    from itinerary.checker import check_compact
    assert check_compact([{"date": d["date"], "stops": [{"place_id": p["id"]} for p in d["stops"]]} for d in days],
                         {"node/1": a, "node/2": b}, DRY2, DATES2, ["node/1", "node/2"]) == []


def test_ideal_days_use_fewest_days_and_the_driest_one():
    w = {"2030-01-01": {"rain_prob": 30}, "2030-01-02": {"rain_prob": 5}}
    ps = [_place("node/1", 15.30, 74.00), _place("node/2", 15.31, 74.01, outdoor=True)]
    days, left = agent.build_compact(ps, w, DATES2)
    assert left == [] and [d["date"] for d in days] == ["2030-01-02"]


def test_ideal_days_leave_out_only_what_cannot_fit():
    far = [_place("node/1", 15.0, 74.0), _place("node/2", 16.0, 74.0), _place("node/3", 17.0, 74.0)]
    days, left = agent.build_compact(far, DRY2, DATES2)  # 3 far-apart places, 2 days
    assert len(left) == 1 and len(days) == 2


def test_sparse_relaxed_still_obeys_the_rain_rule(tmp_path, leh_world):
    llm = leh_llm(relaxed_day2=("node/5361167922",))  # outdoor viewpoint on the 63% day...
    result = agent.run("Leh", 2, ["viewpoints"], "2030-01-01", llm, log_dir=str(tmp_path))
    first = [e for e in events(result["log_path"]) if e["event"] == "check"][0]
    assert any("[relaxed]" in v and "rain chance 63%" in v for v in first["violations"])  # caught
    assert result["status"] == "ok" and result["repair"]["relaxed_built_in_code"]  # then fixed in code
    rainy_day = result["options"][0]["days"][1]
    assert all(not s["outdoor"] for s in rainy_day["stops"])


def test_enough_places_keeps_the_normal_single_plan(tmp_path, monkeypatch, fake_world):
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: PLACES)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))
    assert result["mode"] == "normal" and [o["key"] for o in result["options"]] == ["plan"]
    assert result["time_required"]["hours"] == 1.5 + 2.0 + 0.5  # Fort + Museum + travel


# --- Phase 2: batch-1 logs truncated find_places output in 6 of 7 ok runs -----

def test_log_keeps_full_tool_output(tmp_path, monkeypatch, fake_world):
    many = [dict(PLACES[0], id=f"node/{i}", name=f"Fort number {i}") for i in range(300)]  # ~40k chars
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: many)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))
    logged = next(e for e in events(result["log_path"]) if e["event"] == "tool_call" and e["tool"] == "find_places")
    assert logged["output"] == many


# --- Phase 2: the retry loop has a real deadline, and each attempt gets enough
#     time for a slow-but-working query -----------------------------------------

def test_retry_budget_is_a_real_deadline(tmp_path, monkeypatch, fake_world):
    clock = [0.0]
    monkeypatch.setattr(agent.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(agent.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    timeouts = []

    def slow(lat, lon, categories, endpoint, timeout=None):
        timeouts.append(timeout)
        clock[0] += timeout  # the request uses its whole timeout, then fails
        raise requests.Timeout("read timed out")

    monkeypatch.setattr(tools, "find_places", slow)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))

    assert result["status"] == "failed"
    assert timeouts[0] == agent.PLACES_TIMEOUT_S >= 140  # above batch-1's slowest success (137 s)
    assert clock[0] <= agent.PLACES_DEADLINE_S            # the whole loop stayed inside the budget
    assert all(t >= agent.PLACES_MIN_ATTEMPT_S for t in timeouts)


# --- Weather retry and ambiguous names -------------------------------------------

def test_weather_503_is_retried(tmp_path, monkeypatch, fake_world):
    # Open-Meteo is a free shared service: one 503 must not crash the run.
    calls = []

    def flaky(lat, lon, start_date, end_date):
        calls.append(1)
        if len(calls) == 1:
            raise http_error(503)
        return [{"date": "2030-01-01", "rain_prob": 5, "tmax_c": 25, "tmin_c": 12, "weather_code": 0}]

    monkeypatch.setattr(tools, "get_weather", flaky)
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: PLACES)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))

    assert result["status"] == "ok", result
    weather_calls = [e for e in events(result["log_path"]) if e["event"] == "tool_call" and e["tool"] == "get_weather"]
    assert [c["ok"] for c in weather_calls] == [False, True]


def test_weather_down_is_a_clean_failure(tmp_path, monkeypatch, fake_world):
    def down(lat, lon, start_date, end_date):
        raise http_error(503)

    monkeypatch.setattr(tools, "get_weather", down)
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: PLACES)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))

    assert result["status"] == "failed"
    assert "weather service unavailable" in result["reason"]
    assert not any(e["event"] == "error" for e in events(result["log_path"]))


# Real Nominatim results (trimmed to the fields used).
CAIRO = [
    {"display_name": "Cairo, Alexander County, Illinois, 62914, United States", "class": "boundary", "type": "administrative"},
    {"display_name": "Cairo, Grady County, Georgia, 39828, United States", "class": "boundary", "type": "administrative"},
    {"display_name": "القاهرة, مصر", "class": "place", "type": "city"},
]
LEH = [
    {"display_name": "Leh, India", "class": "boundary", "type": "administrative"},
    {"display_name": "Leh, Leh district, Ladakh, 194101, India", "class": "place", "type": "city"},
    {"display_name": "Leh, Waldkirch, Wahlkreis St. Gallen, St. Gallen, 9213, Schweiz / Suisse / Svizzera / Svizra",
     "class": "place", "type": "hamlet"},
]


def test_ambiguous_city_is_flagged():
    assert agent.other_matches(CAIRO) == ["القاهرة, مصر"]  # Egypt; Georgia (US) is the same country


def test_hamlet_abroad_is_not_flagged():
    assert agent.other_matches(LEH) == []


# --- Phase 2.1: fixes from the batch-2 logs -------------------------------------

def test_relaxed_option_missing_date_becomes_a_free_day(tmp_path, monkeypatch):
    # Cairo, batch 2 (run 20261202-234514): 1 usable place for 2 days; the model
    # returned the relaxed option with only the day it used.
    monkeypatch.setattr(tools, "geocode", lambda city: [
        {"display_name": "Testville", "lat": 34.0, "lon": 77.7, "class": "place", "type": "city", "importance": 0.5}])
    monkeypatch.setattr(tools, "get_weather", lambda lat, lon, start_date, end_date: LEH_WEATHER)
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: LEH_PLACES[1:2])

    def respond(system, prompt):
        if system == agent.PLAN_SYSTEM:
            return {"categories": ["museum"], "reasoning": "test"}
        one_day = {"days": [{"date": "2030-01-01", "stops": [stop("node/1963046411")]}]}
        return {"relaxed": one_day, "compact": one_day, "notes": ""}

    result = agent.run("Testville", 2, ["museums"], "2030-01-01", FakeLLM(respond), log_dir=str(tmp_path))
    assert result["status"] == "ok", result["violations"]
    relaxed = result["options"][0]
    assert [d["date"] for d in relaxed["days"]] == ["2030-01-01", "2030-01-02"]
    assert relaxed["days"][1]["stops"] == []
    fixes = [e for e in events(result["log_path"]) if e["event"] == "decision" and e["what"] == "relaxed option dates"]
    assert fixes and "2030-01-02" in fixes[0]["chosen"]


def test_missing_date_is_still_a_violation_when_places_could_fill_it(tmp_path, leh_world):
    # 3 places for 2 days: a free day is not allowed, so the added day is flagged.
    llm = leh_llm()
    real = llm.responder

    def drop_day2(system, prompt):
        out = real(system, prompt)
        if system == agent.SPARSE_SYSTEM:
            out["relaxed"]["days"] = out["relaxed"]["days"][:1]
        return out
    llm.responder = drop_day2
    result = agent.run("Leh", 2, ["viewpoints"], "2030-01-01", llm, log_dir=str(tmp_path))
    first = [e for e in events(result["log_path"]) if e["event"] == "check"][0]
    assert any("[relaxed]" in v and "2030-01-02" in v for v in first["violations"])  # caught
    assert result["status"] == "ok" and all(d["stops"] for d in result["options"][0]["days"])  # filled in code


RAINY = [{"date": "2030-01-01", "rain_prob": 90, "tmax_c": 3, "tmin_c": 0, "weather_code": 61},
         {"date": "2030-01-02", "rain_prob": 80, "tmax_c": 4, "tmin_c": 1, "weather_code": 61}]
OUTDOOR = [dict(PLACES[0], id=f"node/{i}", name=f"Peak {i}", category="nature") for i in range(4)]
INDOOR = [dict(PLACES[1], id=f"node/{100 + i}", name=f"Museum {i}", lat=26.92 + i / 1000) for i in range(6)]


def _rain_world(monkeypatch, indoor_result):
    calls = []
    monkeypatch.setattr(tools, "geocode", lambda city: [
        {"display_name": "Testville", "lat": 26.9, "lon": 75.8, "class": "place", "type": "city", "importance": 0.8}])
    monkeypatch.setattr(tools, "get_weather", lambda lat, lon, start_date, end_date: RAINY)

    def places(lat, lon, categories, **kw):
        calls.append(list(categories))
        return OUTDOOR if len(calls) == 1 else indoor_result
    monkeypatch.setattr(tools, "find_places", places)
    return calls


def _rain_llm(system, prompt):
    if system == agent.PLAN_SYSTEM:
        return {"categories": ["nature"], "reasoning": "test"}
    return {"days": [{"date": d, "stops": [stop(f"node/{100 + 3 * i + j}") for j in range(3)]}
                     for i, d in enumerate(["2030-01-01", "2030-01-02"])], "notes": ""}


def test_rain_fallback_plans_indoor_places(tmp_path, monkeypatch):
    # Reykjavik, batch 2 (run 20261202-233203): only outdoor places, rain on both days.
    calls = _rain_world(monkeypatch, INDOOR)
    result = agent.run("Testville", 2, ["nature"], "2030-01-01", FakeLLM(_rain_llm), log_dir=str(tmp_path))

    assert result["status"] == "ok", result["violations"]
    assert result["rain_fallback"] is True
    assert calls[1] and all(not tools.CATEGORIES[c]["outdoor"] for c in calls[1])
    assert "nature" not in calls[1]
    fb = [e for e in events(result["log_path"]) if e["event"] == "decision" and e["what"] == "rain fallback"]
    assert fb and "outdoors" in fb[0]["why"]


def test_rain_fallback_with_no_indoor_places_fails_cleanly(tmp_path, monkeypatch):
    _rain_world(monkeypatch, [])
    result = agent.run("Testville", 2, ["nature"], "2030-01-01", FakeLLM(_rain_llm), log_dir=str(tmp_path))
    assert result["status"] == "failed"
    assert "rainy on all requested days" in result["reason"]


def test_overpass_query_declares_a_small_memory_limit():
    q = tools.build_overpass_query(48.85, 2.35, ["museum"], 8000, 25)
    assert f"[maxsize:{tools.OVERPASS_MAXSIZE}]" in q and tools.OVERPASS_MAXSIZE < 512 * 1024 * 1024


def test_overpass_partial_result_is_retried_not_used(monkeypatch):
    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"elements": [], "remark": "runtime error: Query run out of memory using about 64 MB of RAM."}
    monkeypatch.setattr(tools._session, "post", lambda *a, **kw: Resp())
    with pytest.raises(tools.OverpassRuntimeError) as exc:
        tools.find_places(48.85, 2.35, ["museum"])
    assert tools.is_retryable(exc.value)


# --- Audit fixes: city choice, repair round --------------------------------------

# Real Nominatim candidates from batch 2, with importance (trimmed to the fields used).
CAIRO_RANKED = [
    {"display_name": "Cairo, Alexander County, Illinois, 62914, United States", "class": "boundary",
     "type": "administrative", "importance": 0.495, "lat": 37.0, "lon": -89.2},
    {"display_name": "Cairo, Grady County, Georgia, 39828, United States", "class": "boundary",
     "type": "administrative", "importance": 0.476, "lat": 30.9, "lon": -84.2},
    {"display_name": "\u0627\u0644\u0642\u0627\u0647\u0631\u0629, \u0645\u0635\u0631", "class": "place",
     "type": "city", "importance": 0.752, "lat": 30.04, "lon": 31.24},
]
LEH_RANKED = [
    {"display_name": "Leh, India", "class": "boundary", "type": "administrative", "importance": 0.496},
    {"display_name": "Leh, Leh district, Ladakh, 194101, India", "class": "place", "type": "city", "importance": 0.496},
    {"display_name": "Leh, Szikszoi jaras, Magyarorszag", "class": "boundary", "type": "administrative", "importance": 0.538},
]
PARIS_RANKED = [
    {"display_name": "Paris, Ile-de-France, France", "class": "boundary", "type": "administrative", "importance": 0.897},
    {"display_name": "Paris, Lamar County, Texas, United States", "class": "boundary", "type": "administrative", "importance": 0.53},
]


def test_ambiguous_name_picks_the_most_important_city():
    chosen, why = agent.choose_location(CAIRO_RANKED)
    assert chosen["display_name"].endswith("\u0645\u0635\u0631")  # Egypt, not Illinois
    assert "Illinois" in why
    assert all("Egypt" not in m and "\u0645\u0635\u0631" not in m for m in agent.other_matches(CAIRO_RANKED, chosen))
    assert any("Illinois" in m for m in agent.other_matches(CAIRO_RANKED, chosen))


def test_city_choice_does_not_jump_to_a_bigger_foreign_boundary():
    chosen, _ = agent.choose_location(LEH_RANKED)
    assert "Ladakh" in chosen["display_name"]  # not the Hungarian boundary with higher importance


def test_no_city_or_town_keeps_nominatims_first_result():
    chosen, why = agent.choose_location(PARIS_RANKED)
    assert chosen is PARIS_RANKED[0] and "no city or town" in why


def _repair_world(monkeypatch):
    monkeypatch.setattr(tools, "geocode", lambda city: [
        {"display_name": "Testville", "lat": 26.9, "lon": 75.8, "class": "place", "type": "city", "importance": 0.8}])
    monkeypatch.setattr(tools, "get_weather", lambda lat, lon, start_date, end_date: [
        {"date": "2030-01-01", "rain_prob": 5, "tmax_c": 25, "tmin_c": 12, "weather_code": 0}])
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: PLACES)


def test_failed_check_is_repaired_once(tmp_path, monkeypatch):
    # The London/Udaipur pattern from batch 2: a stop whose id was not retrieved.
    _repair_world(monkeypatch)
    prompts = []

    def respond(system, prompt):
        if system == agent.PLAN_SYSTEM:
            return {"categories": ["history", "museum", "park"], "reasoning": "test"}
        prompts.append(prompt)
        bad = "way/1" if len(prompts) == 1 else "node/1"  # wrong id prefix first, fixed on repair
        return {"days": [{"date": "2030-01-01", "stops": [stop(bad), stop("node/2"), stop("node/3")]}], "notes": ""}

    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(respond), log_dir=str(tmp_path))
    assert result["status"] == "ok", result["violations"]
    assert result["repair"] == {"before": 1, "after": 0, "used": True}
    assert "way/1" in prompts[1] and "was not retrieved" in prompts[1]  # the violations were sent back
    checks = [e for e in events(result["log_path"]) if e["event"] == "check"]
    assert [c["attempt"] for c in checks] == [1, 2] and [c["passed"] for c in checks] == [False, True]


def test_repair_that_makes_things_worse_is_not_used(tmp_path, monkeypatch):
    _repair_world(monkeypatch)
    n = [0]

    def respond(system, prompt):
        if system == agent.PLAN_SYSTEM:
            return {"categories": ["history"], "reasoning": "test"}
        n[0] += 1
        if n[0] == 1:
            return {"days": [{"date": "2030-01-01", "stops": [stop("node/1"), stop("node/9")]}], "notes": ""}
        return {"days": [{"date": "2030-01-01", "stops": [stop("node/8"), stop("node/9")]}], "notes": ""}

    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(respond), log_dir=str(tmp_path))
    assert result["status"] == "violations"
    assert result["repair"] == {"before": 1, "after": 2, "used": False}
    assert [s["place_id"] for s in result["days"][0]["stops"]] == ["node/1", "node/9"]


def test_passing_plan_makes_no_repair_call(tmp_path, monkeypatch, fake_world):
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: PLACES)
    llm = FakeLLM(fake_llm)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", llm, log_dir=str(tmp_path))
    assert result["status"] == "ok" and result["repair"] is None
    assert not any(e["event"] == "llm_call" and e["step_name"].endswith("_repair")
                   for e in events(result["log_path"]))


# --- Saved places: an Overpass outage falls back to the last good answer ----------

def plan_three(system, prompt):
    if system == agent.PLAN_SYSTEM:
        return {"categories": ["history", "museum", "park"], "reasoning": "test"}
    return fake_llm(system, prompt)


def _all_servers_down(lat, lon, categories, **kw):
    raise requests.ConnectTimeout("overpass-api.de unreachable")


def test_successful_search_is_saved_and_used_when_overpass_is_down(tmp_path, monkeypatch, fake_world):
    # Like real Overpass, return only the categories asked for.
    monkeypatch.setattr(tools, "find_places",
                        lambda lat, lon, categories, **kw: [p for p in PLACES if p["category"] in categories])
    first = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(plan_three), log_dir=str(tmp_path))
    assert first["status"] == "ok" and first["places_source"] is None  # live

    monkeypatch.setattr(tools, "find_places", _all_servers_down)
    second = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(plan_three), log_dir=str(tmp_path))
    assert second["status"] == "ok", second
    assert second["places_source"]["live"] is False and second["places_source"]["missing"] == []
    assert [s["name"] for s in second["days"][0]["stops"]] == ["Fort", "Museum"]
    decision = [e for e in events(second["log_path"])
                if e["event"] == "decision" and e["what"] == "places source"]
    assert decision and decision[0]["chosen"].startswith("saved places")


def test_outage_with_nothing_saved_still_fails_cleanly(tmp_path, monkeypatch, fake_world):
    monkeypatch.setattr(tools, "find_places", _all_servers_down)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))
    assert result["status"] == "failed"
    assert result["reason"].startswith("places service unavailable")


def test_saved_places_combine_by_category_and_report_what_is_missing():
    from itinerary import places_cache
    places_cache.save(26.9, 75.8, ["history", "museum"], PLACES, source="test")
    got = places_cache.load(26.9, 75.8, ["museum", "food"])
    assert [p["name"] for p in got["places"]] == ["Museum"]
    assert got["categories"] == ["museum"] and got["missing"] == ["food"]
    assert places_cache.load(26.9, 75.8, ["food"]) is None
    assert places_cache.load(40.0, 10.0, ["museum"]) is None  # another city


def test_old_saved_places_are_not_used():
    from datetime import datetime, timedelta, timezone
    from itinerary import places_cache
    old = (datetime.now(timezone.utc) - timedelta(days=places_cache.MAX_AGE_DAYS + 1)).isoformat()
    places_cache.save(26.9, 75.8, ["museum"], PLACES, source="test", fetched=old)
    assert places_cache.load(26.9, 75.8, ["museum"]) is None


def test_live_search_is_always_tried_first_even_with_saved_places(tmp_path, monkeypatch, fake_world):
    from itinerary import places_cache
    places_cache.save(26.9, 75.8, ["history", "museum", "park"], [dict(p, name="old " + p["name"]) for p in PLACES],
                      source="test")
    calls = []

    def live(lat, lon, categories, **kw):
        calls.append(categories)
        return [p for p in PLACES if p["category"] in categories]
    monkeypatch.setattr(tools, "find_places", live)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(plan_three), log_dir=str(tmp_path))
    assert calls and result["places_source"] is None  # live answer used, saved copy ignored
    assert all(not p["name"].startswith("old ") for p in result["places"])


# --- Relaxed option built in code when the model's still breaks a rule -----------

RISHIKESH_LIKE = [  # one place ~19 km from the others (Rajaji, Rishikesh dev run)
    {"id": "node/1", "name": "Viewpoint", "category": "viewpoint", "outdoor": True, "lat": 30.10, "lon": 78.30, "notable": False},
    {"id": "node/2", "name": "Waterfall", "category": "nature", "outdoor": True, "lat": 30.11, "lon": 78.31, "notable": False},
    {"id": "node/3", "name": "Temple", "category": "religious", "outdoor": False, "lat": 30.12, "lon": 78.32, "notable": False},
    {"id": "node/4", "name": "Far Park", "category": "nature", "outdoor": True, "lat": 29.95, "lon": 78.22, "notable": False},
]


def test_relaxed_is_built_in_code_when_the_repair_still_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "geocode", lambda city: [
        {"display_name": "Testville", "lat": 30.1, "lon": 78.3, "class": "place", "type": "town", "importance": 0.5}])
    monkeypatch.setattr(tools, "get_weather", lambda lat, lon, start_date, end_date: [
        {"date": "2030-01-01", "rain_prob": 5, "tmax_c": 20, "tmin_c": 8, "weather_code": 0},
        {"date": "2030-01-02", "rain_prob": 10, "tmax_c": 20, "tmin_c": 8, "weather_code": 0}])
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: RISHIKESH_LIKE)

    def respond(system, prompt):
        if system == agent.PLAN_SYSTEM:
            return {"categories": ["nature", "religious", "viewpoint"], "reasoning": "test"}
        # Always puts the far park with the others: breaks the 15 km rule twice.
        return {"relaxed": {"days": [
            {"date": "2030-01-01", "stops": [stop("node/4"), stop("node/1")]},
            {"date": "2030-01-02", "stops": [stop("node/2"), stop("node/3")]}]}, "notes": ""}

    result = agent.run("Testville", 2, ["nature"], "2030-01-01", FakeLLM(respond), log_dir=str(tmp_path))
    assert result["status"] == "ok", result["violations"]
    assert result["repair"]["relaxed_built_in_code"] is True
    relaxed = result["options"][0]
    far_day = next(d for d in relaxed["days"] if any(s["place_id"] == "node/4" for s in d["stops"]))
    assert [s["place_id"] for s in far_day["stops"]] == ["node/4"]  # alone on its day
    assert all(d["stops"] for d in relaxed["days"])
    assert sorted(s["place_id"] for d in relaxed["days"] for s in d["stops"]) == ["node/1", "node/2", "node/3", "node/4"]
    built = [e for e in events(result["log_path"]) if e["event"] == "decision" and e["what"] == "relaxed option"]
    assert built and built[0]["chosen"] == "built in code"


def test_build_relaxed_spreads_evenly_and_uses_every_day():
    ps = [_place(f"node/{i}", 15.30 + i / 1000, 74.0) for i in range(4)]
    days, left = agent.build_relaxed(ps, DRY2, DATES2)
    assert left == [] and [len(d["stops"]) for d in days] == [2, 2]


def test_build_relaxed_allows_a_free_day_only_with_fewer_places_than_days():
    days, left = agent.build_relaxed([_place("node/1", 15.3, 74.0)], DRY2, DATES2)
    assert left == [] and sorted(len(d["stops"]) for d in days) == [0, 1]
