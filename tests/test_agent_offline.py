"""End-to-end agent test with no network: tools and model are faked."""
import json

from itinerary import agent, tools
from itinerary.llm import FakeLLM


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
    monkeypatch.setattr(tools, "find_places", lambda lat, lon, categories: [
        {"id": "node/1", "name": "Fort", "category": "history", "outdoor": True, "lat": 26.98, "lon": 75.85, "notable": True},
        {"id": "node/2", "name": "Museum", "category": "museum", "outdoor": False, "lat": 26.92, "lon": 75.82, "notable": False},
    ])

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
