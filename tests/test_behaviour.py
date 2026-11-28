"""Extra tests for limits, concurrency, and crash recovery."""

from __future__ import annotations

import io
import sqlite3
import threading
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def make_client(tmp_path: Path, **kwargs) -> TestClient:
    settings = Settings(data_dir=tmp_path / "data", **kwargs)
    return TestClient(create_app(settings))


def submit(client: TestClient, round_number: int, content: bytes = b"w") -> object:
    return client.post(
        "/weights",
        data={"round": str(round_number)},
        files={"file": (f"w{round_number}.bin", io.BytesIO(content))},
    )


def test_weight_size_limit(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10, max_weight_bytes=8)
    too_big = client.post(
        "/weights",
        files={"file": ("big.bin", io.BytesIO(b"x" * 9))},
    )
    assert too_big.status_code == 413
    assert too_big.json()["error"]["code"] == "weight_too_large"
    assert client.get("/status").json()["pending_count"] == 0
    assert client.get("/status").json()["next_round"] == 1
    assert not list((tmp_path / "data" / "weights").glob(".*"))

    ok = submit(client, 1, b"x" * 8)
    assert ok.status_code == 201


def test_upload_must_be_multipart(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.post(
        "/weights", content=b"raw", headers={"content-type": "application/octet-stream"}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "file_required"


def test_concurrent_reports_first_wins(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    for round_number in (1, 2, 3, 4):
        submit(client, round_number)

    losses = [0.5, 0.4, 0.35, 0.3]
    results: dict[int, list[dict]] = {round_number: [] for round_number in range(1, 5)}
    barrier = threading.Barrier(16)

    def worker(round_number: int, loss: float) -> None:
        barrier.wait()
        response = client.post(
            "/loss", json={"round": round_number, "loss": loss}
        )
        results[round_number].append(response.json())

    threads = [
        threading.Thread(target=worker, args=(round_number, loss))
        for round_number, loss in enumerate(losses, start=1)
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    for round_number, responses in results.items():
        accepted = [response for response in responses if response["accepted"]]
        assert len(accepted) == 1, responses
        assert accepted[0]["loss"] == losses[round_number - 1]

    state = client.get("/status").json()
    assert state["last_decided_round"] == 4
    assert state["best_round"] == 4
    assert state["best_loss"] == 0.3


def test_simultaneous_weight_submissions_are_serialized(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    statuses: list[int] = []
    barrier = threading.Barrier(6)

    def worker(content: bytes) -> None:
        barrier.wait()
        response = client.post("/weights", files={"file": ("w.bin", io.BytesIO(content))})
        statuses.append(response.status_code)

    threads = [threading.Thread(target=worker, args=(bytes([i]),)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(statuses) == [201] * 6
    assert client.get("/status").json()["submitted_through"] == 6


def test_recovery_rebuilds_decisions_and_files(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    for round_number in (1, 2):
        submit(client, round_number)
    client.post("/loss", json={"round": 1, "loss": 0.5})
    client.post("/loss", json={"round": 2, "loss": 0.4})

    # Simulate a crash that left round 2 reported but not judged, an orphan
    # weight file, and a stale temporary upload.
    db_path = tmp_path / "data" / "early_stop.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE rounds SET status = 'pending', decided_at = NULL WHERE round = 2")
    conn.execute(
        "UPDATE job SET best_round = 1, best_loss = 0.5, last_decided_round = 1"
    )
    conn.commit()
    conn.close()
    weights_dir = tmp_path / "data" / "weights"
    (weights_dir / "round-00000099-deadbeef.bin").write_bytes(b"orphan")
    (weights_dir / ".upload-stale").write_bytes(b"stale")

    restarted = TestClient(create_app(Settings(data_dir=tmp_path / "data", patience=10, max_pending=10)))
    state = restarted.get("/status").json()
    assert state["last_decided_round"] == 2
    assert state["best_round"] == 2
    assert state["best_loss"] == 0.4
    assert not (weights_dir / "round-00000099-deadbeef.bin").exists()
    assert not (weights_dir / ".upload-stale").exists()
    # Round 1's weight lost to round 2 and was discarded by recovery.
    assert restarted.get("/weights/1").status_code == 404
    assert restarted.get("/best").content == b"w"


def test_defaults_from_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "env-data"))
    monkeypatch.setenv("PATIENCE", "5")
    monkeypatch.setenv("MAX_PENDING", "2")
    settings = Settings.from_env()
    assert settings.data_dir == tmp_path / "env-data"
    assert settings.patience == 5
    assert settings.max_pending == 2
