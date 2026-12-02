"""Plain-English output: failures explain why and what to do; raw errors stay in the log."""
import main


def _explain(**result):
    return main.explain_failure(result)


def test_places_outage_is_explained_with_attempt_count():
    why, todo = _explain(status="failed", reason="places service unavailable after 4 attempts: attempt 1 ...")
    assert "4 tries" in why and "OpenStreetMap" in why
    assert "few minutes" in todo


def test_weather_outage_is_explained():
    why, _ = _explain(status="failed", reason="weather service unavailable after 3 attempts: ...")
    assert "3 tries" in why and "weather" in why


def test_unknown_city_suggests_adding_the_country():
    _, todo = _explain(status="failed", reason="could not find a place called 'Atlantis'")
    assert "country" in todo


def test_all_outdoor_and_rainy_suggests_other_dates():
    why, todo = _explain(status="failed",
                         reason="every place found is outdoors and it is rainy on all requested days")
    assert "40%" in why and "--start" in todo


def test_daily_quota_is_explained():
    why, _ = _explain(status="crashed", error="QuotaExhausted: HTTP 429: ...")
    assert "quota" in why


def test_unknown_crash_points_to_the_log():
    why, todo = _explain(status="crashed", error="KeyError: 'days'")
    assert "unexpected" in why and "log" in todo


def test_failure_output_hides_the_raw_error(capsys):
    main.print_result({"status": "failed", "reason": "places service unavailable after 4 attempts: "
                       "attempt 1 (overpass-api.de): HTTPError: 502 Server Error",
                       "log_path": "logs/x.jsonl",
                       "cost": {"total_ms": 1000, "tokens_total": 1, "llm_calls": 1, "tool_calls": 4}})
    out = capsys.readouterr().out
    assert "Sorry, I could not plan this trip." in out
    assert "502" not in out
    assert "logs/x.jsonl" in out
