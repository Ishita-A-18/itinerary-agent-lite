import pytest


@pytest.fixture(autouse=True)
def isolated_places_cache(tmp_path, monkeypatch):
    """Tests never read or write the real saved-places file."""
    monkeypatch.setenv("PLACES_CACHE_PATH", str(tmp_path / "places_cache.json"))
