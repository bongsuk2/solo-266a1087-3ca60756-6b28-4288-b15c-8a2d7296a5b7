"""Tests for a few finer points of the state machine."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def make_client(tmp_path: Path, **kwargs) -> TestClient:
    return TestClient(
        create_app(Settings(data_dir=tmp_path / "data", **kwargs))
    )


def test_duplicate_submission_preserves_existing_weight(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    client.post("/weights", files={"file": ("w1.bin", io.BytesIO(b"original"))})

    retry = client.post(
        "/weights",
        data={"round": "1"},
        files={"file": ("w1.bin", io.BytesIO(b"replacement"))},
    )
    assert retry.status_code == 409
    assert retry.json()["error"]["code"] == "round_already_submitted"
    assert client.get("/weights/1").content == b"original"


def test_pending_limit_checked_before_reading_body(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=1)
    client.post("/weights", files={"file": ("w1.bin", io.BytesIO(b"a"))})

    response = client.post(
        "/weights", files={"file": ("w2.bin", io.BytesIO(b"b" * 1024))}
    )
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "pending_limit_reached"


def test_judged_round_weights_are_not_redownloadable(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    for round_number in (1, 2):
        client.post(
            "/weights",
            data={"round": str(round_number)},
            files={"file": ("w.bin", io.BytesIO(b"x"))},
        )
    client.post("/loss", json={"round": 1, "loss": 0.4})
    client.post("/loss", json={"round": 2, "loss": 0.5})

    # Round 1 stays the best and is retained; round 2 lost and is gone.
    assert client.get("/weights/1").status_code == 200
    assert client.get("/weights/2").status_code == 404
    # The judging response already made the loss available.
    pending = client.get("/weights").json()
    assert pending["weights"] == []


def test_stop_round_is_earliest_trigger_after_many_reports(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=3, max_pending=10)
    for round_number in (1, 2, 3, 4, 5, 6):
        client.post(
            "/weights",
            data={"round": str(round_number)},
            files={"file": ("w.bin", io.BytesIO(b"x"))},
        )

    # Report everything out of order with losses that never improve on round 1.
    for round_number, loss in [(6, 0.9), (5, 0.8), (4, 0.7), (3, 0.6), (2, 0.55)]:
        client.post("/loss", json={"round": round_number, "loss": loss})
    state = client.get("/status").json()
    assert state["stopped"] is False
    # Nothing can be judged until round 1 has a loss.
    assert state["last_decided_round"] == 0

    body = client.post("/loss", json={"round": 1, "loss": 0.5}).json()
    # Rounds 1..4 are judged: 4 is the third round without a new best.
    assert body["stopped"] is True
    assert body["stop_round"] == 4
    assert body["best_round"] == 1
    assert body["last_decided_round"] == 4
    assert client.get("/weights/5").status_code == 404
    assert client.get("/weights/6").status_code == 404
