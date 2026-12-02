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


# --- Phase 2: Overpass 502s crashed 7 of 22 batch runs (no retry) -------------

def test_places_502_is_retried_on_next_endpoint(tmp_path, monkeypatch, fake_world):
    calls = []

    def flaky(lat, lon, categories, endpoint, timeout=None):
        calls.append(endpoint)
        if len(calls) == 1:
            raise http_error(502)  # what the batch logs showed, ~180 ms after the request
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


# --- Phase 2 feature: sparse data (batch 1: Leh, 3 places for 2 days -> empty day 2)

LEH_PLACES = [
    {"id": "node/5361167922", "name": "View on Shey Palace", "category": "viewpoint", "outdoor": True,
     "lat": 33.99493, "lon": 77.69988, "notable": False},
    {"id": "node/1963046411", "name": "Stakna Gompa", "category": "religious", "outdoor": False,
     "lat": 34.00511, "lon": 77.68495, "notable": True},
    {"id": "way/186122436", "name": "Thiksey Gompa", "category": "religious", "outdoor": False,
     "lat": 34.05655, "lon": 77.66675, "notable": True},
]
LEH_WEATHER = [  # the real batch-1 forecast: day 1 dry, day 2 snow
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


def test_sparse_compact_must_use_every_place(tmp_path, leh_world):
    llm = leh_llm(compact_ids=["node/1963046411", "way/186122436"])  # viewpoint left out
    result = agent.run("Leh", 2, ["viewpoints"], "2030-01-01", llm, log_dir=str(tmp_path))
    assert result["status"] == "violations"
    assert any("[compact] places left out: View on Shey Palace" in v for v in result["violations"])


def test_sparse_relaxed_still_obeys_the_rain_rule(tmp_path, leh_world):
    llm = leh_llm(relaxed_day2=("node/5361167922",))  # outdoor viewpoint on the 63% day...
    result = agent.run("Leh", 2, ["viewpoints"], "2030-01-01", llm, log_dir=str(tmp_path))
    assert any("[relaxed]" in v and "rain chance 63%" in v for v in result["violations"])


def test_enough_places_keeps_the_normal_single_plan(tmp_path, monkeypatch, fake_world):
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: PLACES)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))
    assert result["mode"] == "normal" and [o["key"] for o in result["options"]] == ["plan"]
    assert result["time_required"]["hours"] == 1.5 + 2.0 + 0.5  # Fort + Museum + travel


# --- Phase 2: batch-1 logs truncated find_places output in 5 of 8 ok runs -----

def test_log_keeps_full_tool_output(tmp_path, monkeypatch, fake_world):
    many = [dict(PLACES[0], id=f"node/{i}", name=f"Fort number {i}") for i in range(300)]  # ~40k chars
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories, **kw: many)
    result = agent.run("Testville", 1, ["history"], "2030-01-01", FakeLLM(fake_llm), log_dir=str(tmp_path))
    logged = next(e for e in events(result["log_path"]) if e["event"] == "tool_call" and e["tool"] == "find_places")
    assert logged["output"] == many


# --- Phase 2, round 2: Istanbul run 20261202-122657 timed out 3 attempts at 100 s
#     each and ran 318 s despite a "240 s" limit --------------------------------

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
    assert timeouts[0] == agent.PLACES_TIMEOUT_S >= 120  # above batch-1's slowest success (113 s)
    assert clock[0] <= agent.PLACES_DEADLINE_S            # the whole loop stayed inside the budget
    assert all(t >= agent.PLACES_MIN_ATTEMPT_S for t in timeouts)


# --- Batch 2 findings ---------------------------------------------------------

def test_weather_503_is_retried(tmp_path, monkeypatch, fake_world):
    # Cherrapunji, batch 2 (run 20261202-130702): one Open-Meteo 503 crashed the run.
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


# Real Nominatim results from batch 2 (trimmed to the fields used).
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
