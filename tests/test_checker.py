from itinerary.checker import check

PLACES = {
    "node/1": {"name": "Fort", "outdoor": True, "lat": 26.98, "lon": 75.85},
    "node/2": {"name": "Museum", "outdoor": False, "lat": 26.92, "lon": 75.82},
    "node/3": {"name": "Far Lake", "outdoor": True, "lat": 27.50, "lon": 76.50},
}
DRY = {"2026-12-02": {"rain_prob": 10}, "2026-12-03": {"rain_prob": 80}}


def day(date, *ids):
    return {"date": date, "stops": [{"place_id": i} for i in ids]}


def test_valid_itinerary_passes():
    assert check([day("2026-12-02", "node/1", "node/2")], PLACES, DRY, ["2026-12-02"]) == []


def test_invented_place_is_flagged():
    v = check([day("2026-12-02", "node/999")], PLACES, DRY, ["2026-12-02"])
    assert any("not retrieved" in x for x in v)


def test_outdoor_on_rainy_day_is_flagged():
    v = check([day("2026-12-03", "node/1")], PLACES, DRY, ["2026-12-03"])
    assert any("rain chance 80%" in x for x in v)


def test_indoor_on_rainy_day_is_fine():
    assert check([day("2026-12-03", "node/2")], PLACES, DRY, ["2026-12-03"]) == []


def test_duplicate_place_is_flagged():
    v = check([day("2026-12-02", "node/2"), day("2026-12-03", "node/2")], PLACES, DRY,
              ["2026-12-02", "2026-12-03"])
    assert any("already used" in x for x in v)


def test_far_apart_stops_are_flagged():
    v = check([day("2026-12-02", "node/1", "node/3")], PLACES, DRY, ["2026-12-02"])
    assert any("km apart" in x for x in v)


def test_missing_day_is_flagged():
    v = check([day("2026-12-02", "node/2")], PLACES, DRY, ["2026-12-02", "2026-12-03"])
    assert any("requested" in x for x in v)


# --- Phase 2: the "ideal day(s)" option for sparse data -----------------------
from itinerary.checker import check_compact

BOTH = ["2026-12-02", "2026-12-03"]


def test_compact_on_a_subset_of_dates_passes():
    assert check_compact([day("2026-12-02", "node/1", "node/2")], PLACES, DRY, BOTH, ["node/1", "node/2"]) == []


def test_compact_must_use_every_place():
    v = check_compact([day("2026-12-02", "node/2")], PLACES, DRY, BOTH, ["node/1", "node/2"])
    assert any("left out: Fort" in x for x in v)


def test_compact_dates_must_be_requested():
    v = check_compact([day("2026-12-09", "node/2")], PLACES, DRY, BOTH, ["node/2"])
    assert any("not all among requested" in x for x in v)


def test_empty_day_allowed_only_when_asked():
    days = [day("2026-12-02", "node/2"), day("2026-12-03")]
    assert any("no stops" in x for x in check(days, PLACES, DRY, BOTH))
    assert check(days, PLACES, DRY, BOTH, allow_empty_days=True) == []



def test_more_than_five_stops_a_day_is_flagged():
    many = [{"id": f"node/{i}", "name": f"P{i}", "category": "museum", "outdoor": False,
             "lat": 26.9 + i / 1000, "lon": 75.8} for i in range(6)]
    by_id = {p["id"]: p for p in many}
    days = [{"date": "2030-01-01", "stops": [{"place_id": p["id"]} for p in many]}]
    v = check(days, by_id, {"2030-01-01": {"rain_prob": 0}}, ["2030-01-01"])
    assert any("6 stops (more than 5)" in x for x in v)
    assert not check([{"date": "2030-01-01", "stops": days[0]["stops"][:5]}], by_id,
                     {"2030-01-01": {"rain_prob": 0}}, ["2030-01-01"])
