import pytest
from fastapi.testclient import TestClient

import metrics.db as db
from router import main

PAYLOAD = dict(distance_km=5, prep_time_min=10, traffic_level=1, is_rain=0, items=2, hour=18)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "CONFIG_PATH", tmp_path / "cfg.json")
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "m.db")
    db.init_db()
    return TestClient(main.app)


def serve(client, uid):
    return client.post("/predict", json=dict(PAYLOAD, user_id=uid)).json()["served_by"]


def test_default_is_v1(client):
    assert all(serve(client, f"u{i}") == "v1" for i in range(30))


def test_zero_percent_is_all_v1(client):
    client.post("/config", json={"mode": "canary", "v2_percent": 0})
    assert all(serve(client, f"u{i}") == "v1" for i in range(100))


def test_hundred_percent_is_all_v2(client):
    client.post("/config", json={"mode": "canary", "v2_percent": 100})
    assert all(serve(client, f"u{i}") == "v2" for i in range(100))


def test_user_pinning(client):
    client.post("/config", json={"mode": "canary", "v2_percent": 30})
    assert len({serve(client, "same_user") for _ in range(20)}) == 1


def test_split_is_close_to_target(client):
    client.post("/config", json={"mode": "canary", "v2_percent": 20})
    share = sum(serve(client, f"u{i}") == "v2" for i in range(500)) / 500
    assert 0.14 < share < 0.26


def test_broken_config_falls_back_to_v1(client):
    main.CONFIG_PATH.write_text("not json at all")
    assert serve(client, "u1") == "v1"


def test_shadow_never_serves_v2(client):
    client.post("/config", json={"mode": "shadow", "v2_percent": 100})
    assert all(serve(client, f"u{i}") == "v1" for i in range(50))


def test_label_update(client):
    rid = client.post("/predict", json=dict(PAYLOAD, user_id="u1")).json()["request_id"]
    client.post("/label", json={"request_id": rid, "actual": 33.3})
    from contextlib import closing
    with closing(db.connect()) as c:
        assert c.execute("SELECT actual FROM requests WHERE id=?", (rid,)).fetchone()[0] == 33.3


def test_v2_failure_falls_back_to_v1(client, monkeypatch):
    def boom(_):
        raise RuntimeError("v2 crashed")

    monkeypatch.setattr(main.v2, "predict", boom)
    client.post("/config", json={"mode": "shadow", "v2_percent": 0})
    r = client.post("/predict", json=dict(PAYLOAD, user_id="u1"))
    assert r.status_code == 200
    assert r.json()["served_by"] == "v1"

