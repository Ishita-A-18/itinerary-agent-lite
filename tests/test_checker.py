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
