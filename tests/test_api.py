"""End-to-end tests for the early-stopping API."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def make_client(tmp_path: Path, *, patience: int = 3, max_pending: int = 4) -> TestClient:
    settings = Settings(
        data_dir=tmp_path / "data", patience=patience, max_pending=max_pending
    )
    return TestClient(create_app(settings))


def restart(client: TestClient, tmp_path: Path, **kwargs) -> TestClient:
    settings = Settings(**{"data_dir": tmp_path / "data", **kwargs})
    return TestClient(create_app(settings))


def submit(client: TestClient, round_number: int | None = None, content: bytes | None = None):
    data = {"round": str(round_number)} if round_number is not None else {}
    files = {"file": (f"w{round_number or 0}.bin", io.BytesIO(content or b"weights"))}
    return client.post("/weights", data=data, files=files)


def report(client: TestClient, round_number: int, loss: float):
    return client.post("/loss", json={"round": round_number, "loss": loss})


def status(client: TestClient) -> dict:
    response = client.get("/status")
    assert response.status_code == 200
    return response.json()


def test_first_best_and_state(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    assert status(client)["state"] == "running"
    assert status(client)["next_round"] == 1

    response = submit(client, 1)
    assert response.status_code == 201
    assert response.json()["round"] == 1
    assert status(client)["pending_count"] == 1

    response = report(client, 1, 0.9)
    assert response.status_code == 200
    body = response.json()
    assert body["best_round"] == 1
    assert body["last_decided_round"] == 1
    assert body["accepted"] is True

    best = client.get("/best")
    assert best.status_code == 200
    assert best.content == b"weights"
    assert best.headers["x-round"] == "1"


def test_submission_requires_next_round(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    assert submit(client, 2).status_code == 409
    assert submit(client, 1).status_code == 201
    assert submit(client, 1).status_code == 409
    assert submit(client, 3).status_code == 409
    # Omitting the round submits the next expected one.
    response = client.post(
        "/weights", files={"file": ("w2.bin", io.BytesIO(b"w2"))}
    )
    assert response.status_code == 201
    assert response.json()["round"] == 2


def test_out_of_order_reports_decide_longest_prefix(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10)
    for round_number in (1, 2, 3):
        assert submit(client, round_number).status_code == 201

    # Round 3's result arrives first: it cannot be judged yet.
    body = report(client, 3, 0.5).json()
    assert body["last_decided_round"] == 0
    assert body["best_round"] is None
    assert body["next_round"] == 4

    body = report(client, 2, 0.4).json()
    assert body["last_decided_round"] == 0

    # Round 1 closes the prefix, so all three are judged in order.
    body = report(client, 1, 0.3).json()
    assert body["last_decided_round"] == 3
    assert body["best_round"] == 1  # 1 -> 0.3, 2 -> 0.4, 3 -> 0.5

    # Only the best weight survives.
    assert client.get("/weights/2").status_code == 404
    assert client.get("/weights/3").status_code == 404
    assert client.get("/weights/1").status_code == 200


def test_first_report_per_round_wins(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10)
    submit(client, 1)
    first = report(client, 1, 1.0).json()
    assert first["accepted"] is True
    assert first["best_loss"] == 1.0

    second = report(client, 1, 0.1).json()
    assert second["accepted"] is False
    assert second["duplicate_reason"] == "already_decided"
    assert second["best_loss"] == 1.0
    assert second["loss"] == 1.0

    # A duplicate for a round still waiting for earlier rounds is also ignored.
    submit(client, 2)
    submit(client, 3)
    assert report(client, 3, 0.2).json()["accepted"] is True
    duplicate = report(client, 3, 0.05).json()
    assert duplicate["accepted"] is False
    assert duplicate["duplicate_reason"] == "already_reported"
    assert duplicate["loss"] == 0.2


def test_pending_limit_rejects_weights_but_accepts_reports(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=2)
    assert submit(client, 1).status_code == 201
    assert submit(client, 2).status_code == 201

    blocked = submit(client, 3)
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "pending_limit_reached"

    state = status(client)
    assert state["state"] == "waiting_for_slot"
    assert state["can_continue"] is True
    assert state["needs_slot"] is True
    assert state["can_submit"] is False
    assert state["stopped"] is False

    # Reports are still processed; judging a round frees a slot.
    assert report(client, 1, 0.7).status_code == 200
    assert status(client)["pending_count"] == 1
    assert submit(client, 3).status_code == 201


def test_patience_stops_and_cleans_up(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=2, max_pending=10)
    for round_number in (1, 2, 3, 4):
        assert submit(client, round_number).status_code == 201

    assert report(client, 1, 0.5).json()["stopped"] is False
    assert report(client, 2, 0.6).json()["stopped"] is False  # 1 stale

    # Round 3 is the second consecutive round without a new best.
    body = report(client, 3, 0.7).json()
    assert body["stopped"] is True
    assert body["stop_round"] == 3
    assert body["earliest_stop_round"] == 3
    assert body["best_round"] == 1
    assert body["state"] == "stopped"
    assert body["can_continue"] is False

    # The weight submitted for round 4 is gone, and new weights are refused.
    assert client.get("/weights/4").status_code == 404
    refused = submit(client, 5)
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "stopped"

    stop = client.get("/stop").json()
    assert stop["stopped"] is True
    assert stop["earliest_stop_round"] == 3
    assert stop["best"]["round"] == 1

    best = client.get("/best", params={"upto_round": 3})
    assert best.status_code == 200
    assert best.content == b"weights"
    assert best.headers["x-round"] == "1"


def test_new_best_resets_patience(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=2, max_pending=10)
    for round_number in (1, 2, 3, 4, 5):
        submit(client, round_number)

    assert report(client, 1, 0.9).json()["stopped"] is False
    assert report(client, 2, 0.8).json()["stopped"] is False  # 1 stale
    body = report(client, 3, 0.7).json()  # new best resets the counter
    assert body["stopped"] is False
    assert body["best_round"] == 3
    assert report(client, 4, 0.75).json()["stopped"] is False  # 1 stale
    body = report(client, 5, 0.76).json()  # 2 stale -> stop
    assert body["stopped"] is True
    assert body["stop_round"] == 5
    assert body["best_round"] == 3


def test_equal_loss_is_not_a_new_best(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=1, max_pending=10)
    submit(client, 1)
    submit(client, 2)
    assert report(client, 1, 0.5).json()["stopped"] is False
    body = report(client, 2, 0.5).json()
    assert body["stopped"] is True
    assert body["best_round"] == 1


def test_stop_info_before_stop(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    submit(client, 1)
    report(client, 1, 0.5)
    stop = client.get("/stop").json()
    assert stop["stopped"] is False
    assert stop["best"]["round"] == 1
    assert stop["best_weight_available"] is True


def test_restart_keeps_state_and_can_continue(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    for round_number in (1, 2, 3):
        submit(client, round_number)
    report(client, 3, 0.6)  # blocked on rounds 1 and 2
    report(client, 1, 0.5)

    restarted = restart(client, tmp_path, patience=10, max_pending=10)
    state = status(restarted)
    assert state["last_decided_round"] == 1
    assert state["best_round"] == 1
    assert state["pending_count"] == 2
    assert state["next_round"] == 4

    # Pending weights survive the restart.
    assert restarted.get("/weights/2").status_code == 200
    assert restarted.get("/weights/3").status_code == 200

    body = report(restarted, 2, 0.55).json()
    assert body["last_decided_round"] == 3
    assert body["best_round"] == 1

    best = restarted.get("/best")
    assert best.status_code == 200
    assert best.content == b"weights"


def test_restart_after_stop(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=1, max_pending=10)
    submit(client, 1)
    submit(client, 2)
    report(client, 1, 0.4)
    assert report(client, 2, 0.5).json()["stopped"] is True

    restarted = restart(client, tmp_path, patience=1, max_pending=10)
    stop = restarted.get("/stop").json()
    assert stop["stopped"] is True
    assert stop["earliest_stop_round"] == 2
    assert restarted.get("/status").json()["state"] == "stopped"
    assert restarted.get("/best", params={"upto_round": 2}).status_code == 200
    assert submit(restarted, 3).status_code == 409
    assert report(restarted, 3, 0.1).status_code == 409


def test_best_download_upto_round(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"r1")
    submit(client, 2, b"r2")
    report(client, 1, 0.9)
    report(client, 2, 0.8)

    best = client.get("/best")
    assert best.content == b"r2"
    # Best is round 2, so a request bounded at round 1 cannot be served.
    assert client.get("/best", params={"upto_round": 1}).status_code == 404
    assert client.get("/best", params={"upto_round": 2}).content == b"r2"


def test_pending_listing(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    for round_number in (1, 2, 3):
        submit(client, round_number)
    report(client, 3, 0.5)

    listed = client.get("/weights").json()
    assert [item["round"] for item in listed["weights"]] == [1, 2, 3]

    fresh = client.get("/weights", params={"include_reported": "false"}).json()
    assert [item["round"] for item in fresh["weights"]] == [1, 2]


def test_invalid_reports(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    submit(client, 1)
    assert client.post("/loss", json={"round": 1}).status_code == 422
    assert client.post("/loss", json={"round": 0, "loss": 0.5}).status_code == 422
    assert client.post("/loss", json={"round": 1, "loss": "abc"}).status_code == 422
    assert client.post("/loss", json={"round": 99, "loss": 0.5}).status_code == 404


def test_report_accepts_form_and_query(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1)
    submit(client, 2)
    response = client.post("/loss", data={"round": "1", "loss": "0.5"})
    assert response.status_code == 200
    assert response.json()["best_round"] == 1
    response = client.post("/loss", params={"round": 2, "loss": 0.25})
    assert response.status_code == 200
    assert response.json()["best_round"] == 2


def test_stop_frees_download_of_best_only(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=1, max_pending=10)
    submit(client, 1, b"r1")
    submit(client, 2, b"r2")
    submit(client, 3, b"r3")
    report(client, 1, 0.5)
    assert report(client, 2, 0.6).json()["stopped"] is True

    # Rounds after the stop point are removed entirely.
    assert client.get("/weights/3").status_code == 404
    # Only the best weight is retained; the losing round's weight is gone.
    assert client.get("/weights/2").status_code == 404
    assert client.get("/best").content == b"r1"
