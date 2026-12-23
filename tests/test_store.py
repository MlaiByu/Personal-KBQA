from app.services import store


def test_stats_cached_reuses_value_and_invalidates(monkeypatch):
    calls = []

    def fake_stats():
        calls.append(1)
        return (2, 5)

    monkeypatch.setattr(store, "stats", fake_stats)
    store.invalidate_stats()

    assert store.stats_cached(ttl=60) == (2, 5)
    assert store.stats_cached(ttl=60) == (2, 5)
    assert len(calls) == 1

    store.invalidate_stats()
    assert store.stats_cached(ttl=60) == (2, 5)
    assert len(calls) == 2
    store.invalidate_stats()


def test_stats_cache_expires(monkeypatch):
    calls = []

    def fake_stats():
        calls.append(1)
        return (1, 1)

    monkeypatch.setattr(store, "stats", fake_stats)
    store.invalidate_stats()

    assert store.stats_cached(ttl=0) == (1, 1)
    assert store.stats_cached(ttl=0) == (1, 1)
    assert len(calls) == 2
    store.invalidate_stats()
