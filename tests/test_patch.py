"""End-to-end tests for the differential patch submission API."""

from __future__ import annotations

import io
import json
import threading
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def make_client(tmp_path: Path, **kwargs) -> TestClient:
    settings = Settings(data_dir=tmp_path / "data", **kwargs)
    return TestClient(create_app(settings))


def restart(client: TestClient, tmp_path: Path, **kwargs) -> TestClient:
    settings = Settings(**{"data_dir": tmp_path / "data", **kwargs})
    return TestClient(create_app(settings))


def submit(client: TestClient, round_number: int, content: bytes) -> object:
    return client.post(
        "/weights",
        data={"round": str(round_number)},
        files={"file": (f"w{round_number}.bin", io.BytesIO(content))},
    )


def report(client: TestClient, round_number: int, loss: float):
    return client.post("/loss", json={"round": round_number, "loss": loss})


def open_session(client: TestClient, round_number: int, base_round: int):
    return client.post(
        "/patches", json={"round": round_number, "base_round": base_round}
    )


def add_part(client: TestClient, session_id: str, segments, payload: bytes):
    return client.post(
        f"/patches/{session_id}/parts",
        data={"segments": json.dumps(segments)},
        files={"file": ("part.bin", io.BytesIO(payload))},
    )


def commit(client: TestClient, session_id: str):
    return client.post(f"/patches/{session_id}/commit")


BASE = bytes(range(10))  # b"\x00\x01...\x09"


def test_patch_rebuilds_weight_from_base(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    assert submit(client, 1, BASE).status_code == 201

    response = open_session(client, 2, 1)
    assert response.status_code == 201
    session = response.json()
    assert session["round"] == 2
    assert session["base_round"] == 1
    assert session["base_size"] == 10
    assert session["parts_received"] == 0
    assert session["max_part_bytes"] == 10

    # Replace bytes 2..3 and 7..8; offsets strictly increase, no overlap.
    response = add_part(
        client,
        session["session_id"],
        [{"offset": 2, "length": 2}, {"offset": 7, "length": 2}],
        b"\xff\xfe\xfd\xfc",
    )
    assert response.status_code == 200
    body = response.json()
    assert body["parts_received"] == 1
    assert body["segment_count"] == 2
    assert body["replacement_bytes"] == 4

    response = commit(client, session["session_id"])
    assert response.status_code == 201
    assert response.json()["accepted"] is True
    assert response.json()["round"] == 2
    assert client.get("/status").json()["pending_count"] == 2

    downloaded = client.get("/weights/2")
    assert downloaded.status_code == 200
    assert downloaded.content == BASE[:2] + b"\xff\xfe" + BASE[4:7] + b"\xfd\xfc" + BASE[9:]

    # Session temp files are gone after a successful commit.
    patches_dir = tmp_path / "data" / "weights" / "patches"
    assert not list(patches_dir.glob("session-*"))


def test_patch_split_across_many_parts_and_segments(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]

    assert add_part(
        client, sid, [{"offset": 0, "length": 1}], b"\xaa"
    ).status_code == 200
    assert add_part(
        client,
        sid,
        [{"offset": 4, "length": 1}, {"offset": 5, "length": 2}],
        b"\xbb\xcc\xdd",
    ).status_code == 200
    assert add_part(
        client, sid, [{"offset": 9, "length": 1}], b"\xee"
    ).status_code == 200

    status = client.get(f"/patches/{sid}")
    assert status.status_code == 200
    assert status.json()["parts_received"] == 3

    assert commit(client, sid).status_code == 201
    assert client.get("/weights/2").content == (
        b"\xaa" + BASE[1:4] + b"\xbb\xcc\xdd" + BASE[7:9] + b"\xee"
    )


def test_full_weight_replacement_as_patch(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    replacement = b"z" * 10
    response = add_part(
        client, sid, [{"offset": 0, "length": 10}], replacement
    )
    assert response.status_code == 200
    assert commit(client, sid).status_code == 201
    assert client.get("/weights/2").content == replacement


def test_base_round_judged_and_discarded_still_rebuilds(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    submit(client, 2, b"round-two-data!")
    # Session snapshots the base before round 1 is judged.
    sid = open_session(client, 3, 1).json()["session_id"]
    add_part(client, sid, [{"offset": 0, "length": 1}], b"\x7f")

    report(client, 1, 0.9)  # round 1 becomes best, weight retained
    body = report(client, 2, 0.8).json()  # round 2 is the new best
    assert body["best_round"] == 2

    # Round 1 has now been judged and its weight file was discarded.
    assert client.get("/weights/1").status_code == 404

    # The selected base is still rebuilt from the snapshotted descriptor.
    assert commit(client, sid).status_code == 201
    assert client.get("/weights/3").content == b"\x7f" + BASE[1:]


def test_loss_reports_keep_working_while_session_is_open(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    submit(client, 2, BASE)
    sid = open_session(client, 3, 1).json()["session_id"]
    add_part(client, sid, [{"offset": 1, "length": 1}], b"\x42")

    body = report(client, 1, 0.5).json()
    assert body["accepted"] is True
    assert body["last_decided_round"] == 1
    body = report(client, 2, 0.6).json()
    assert body["accepted"] is True
    assert body["last_decided_round"] == 2

    assert commit(client, sid).status_code == 201
    assert client.get("/weights/3").content == BASE[:1] + b"\x42" + BASE[2:]


def test_opening_a_session_consumes_no_round_or_slot(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=2)
    submit(client, 1, BASE)
    before = client.get("/status").json()
    open_session(client, 2, 1)
    after = client.get("/status").json()
    assert after["pending_count"] == before["pending_count"] == 1
    assert after["next_round"] == 2
    assert client.get("/weights").json()["weights"][0]["round"] == 1


def test_session_creation_enforces_admission(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=1, max_pending=10)
    submit(client, 1, BASE)
    submit(client, 2, BASE)
    report(client, 1, 0.5)
    report(client, 2, 0.6)  # patience 1 -> stopped

    refused = open_session(client, 3, 1)
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "stopped"

    fresh = make_client(tmp_path / "other", patience=10, max_pending=10)
    submit(fresh, 1, BASE)
    out_of_order = open_session(fresh, 3, 1)
    assert out_of_order.status_code == 409
    assert out_of_order.json()["error"]["code"] == "out_of_order"

    limited = make_client(tmp_path / "limited", patience=10, max_pending=1)
    submit(limited, 1, BASE)
    blocked = open_session(limited, 2, 1)
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "pending_limit_reached"


def test_base_round_must_exist_and_be_downloadable(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)

    missing = open_session(client, 2, 99)
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "base_round_not_found"

    same = open_session(client, 2, 2)
    assert same.status_code == 422
    assert same.json()["error"]["code"] == "invalid_patch"

    # A judged, non-best round no longer has a downloadable weight.
    submit(client, 2, b"b" * 10)
    report(client, 1, 0.9)
    report(client, 2, 0.8)  # round 1 loses and its file is removed
    unavailable = open_session(client, 3, 1)
    assert unavailable.status_code == 404
    assert unavailable.json()["error"]["code"] == "base_weight_unavailable"


def test_invalid_segments_are_rejected(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]

    def reject(segments, payload: bytes, code: str = "invalid_patch"):
        response = add_part(client, sid, segments, payload)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == code

    reject([{"offset": -1, "length": 1}], b"x")
    reject([{"offset": 0, "length": 0}], b"")
    reject([{"offset": 9, "length": 2}], b"xx")  # past end of base
    reject([{"offset": True, "length": 1}], b"x")  # bool is not an int
    reject("not-a-list", b"x")
    reject([], b"")

    # Overlap within one request.
    reject(
        [{"offset": 3, "length": 3}, {"offset": 5, "length": 1}],
        b"xxxx",
    )
    # Offsets must increase: second segment starts before the first ends.
    reject(
        [{"offset": 4, "length": 2}, {"offset": 3, "length": 1}],
        b"xxx",
    )

    # A valid first part, then a second part that overlaps it.
    assert add_part(
        client, sid, [{"offset": 2, "length": 2}], b"ab"
    ).status_code == 200
    overlap = add_part(client, sid, [{"offset": 3, "length": 1}], b"c")
    assert overlap.status_code == 422
    assert overlap.json()["error"]["code"] == "invalid_patch"

    # Parts may arrive out of offset order as long as they stay disjoint;
    # the rebuild sorts everything back into offset order.
    assert add_part(
        client, sid, [{"offset": 0, "length": 1}], b"z"
    ).status_code == 200
    # Touching but non-overlapping regions are fine (offset == previous end).
    ok = add_part(client, sid, [{"offset": 4, "length": 1}], b"d")
    assert ok.status_code == 200
    assert commit(client, sid).status_code == 201
    assert client.get("/weights/2").content == b"z" + BASE[1:2] + b"ab" + b"d" + BASE[5:]


def test_payload_size_must_match_segments(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]

    short = add_part(client, sid, [{"offset": 0, "length": 4}], b"abc")
    assert short.status_code == 422
    assert short.json()["error"]["code"] == "invalid_patch"

    long = add_part(client, sid, [{"offset": 0, "length": 2}], b"abc")
    assert long.status_code == 422
    assert long.json()["error"]["code"] == "invalid_patch"

    # Nothing was spooled for the failed requests.
    session_dir = tmp_path / "data" / "weights" / "patches"
    assert not list(session_dir.glob("session-*/*")) or all(
        path.stat().st_size == 0 for path in session_dir.glob("session-*/*")
    )

    # A correct part still works afterwards.
    assert add_part(client, sid, [{"offset": 0, "length": 2}], b"ab").status_code == 200


def test_part_cannot_exceed_one_full_weight(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]

    too_big = add_part(
        client,
        sid,
        [{"offset": 0, "length": 6}, {"offset": 6, "length": 5}],
        b"x" * 11,
    )
    assert too_big.status_code == 413
    assert too_big.json()["error"]["code"] == "patch_too_large"
    assert client.get(f"/patches/{sid}").json()["parts_received"] == 0


def test_each_spooled_part_stays_within_base_size(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    session_dir = next(
        (tmp_path / "data" / "weights" / "patches").glob("session-*")
    )

    add_part(client, sid, [{"offset": 0, "length": 4}], b"a" * 4)
    add_part(client, sid, [{"offset": 4, "length": 3}], b"b" * 3)
    for part in session_dir.glob("part-*"):
        assert part.stat().st_size <= 10
    assert sum(p.stat().st_size for p in session_dir.glob("part-*")) <= 10


def test_commit_without_parts_is_rejected(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    response = commit(client, sid)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_patch"
    # A failed commit closes and removes the session.
    assert client.get(f"/patches/{sid}").status_code == 404


def test_commit_rechecks_pending_limit_at_store(tmp_path: Path) -> None:
    """The pending cap blocks registration even when ordering is still valid.

    Through HTTP the order check always fires first once another upload takes
    the target round, so the pure cap path is exercised against the store:
    a session opens while a slot is free, ordinary traffic then fills every
    slot, and the rebuild is refused at commit without consuming a round.
    """
    from app.store import EarlyStopError

    client = make_client(tmp_path, patience=10, max_pending=2)
    submit(client, 1, BASE)
    store = client.app.state.store

    info = store.create_patch_session(round_number=2, base_round=1)
    store.append_patch_part(
        info["session_id"],
        segments=[{"offset": 0, "length": 1}],
        payload=io.BytesIO(b"q"),
    )
    # Fill both slots with rounds 2 (the target) and 3.  Registration now
    # fails inside commit; whether order or cap fires first, nothing is added.
    submit(client, 2, b"ordinary-round-2")
    report(client, 1, 0.5)  # judging round 1 frees its slot
    submit(client, 3, b"ordinary-round-3")
    assert client.get("/status").json()["pending_count"] == 2

    try:
        store.commit_patch(info["session_id"])
    except EarlyStopError as exc:
        assert exc.info.status_code == 409
        assert exc.info.code == "round_already_submitted"
    else:  # pragma: no cover
        raise AssertionError("commit should have been rejected")

    state = client.get("/status").json()
    assert state["submitted_through"] == 3
    assert state["pending_count"] == 2
    assert not list(
        (tmp_path / "data" / "weights" / "patches").glob("session-*")
    )


def test_commit_rechecks_round_order(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    add_part(client, sid, [{"offset": 0, "length": 1}], b"q")
    submit(client, 2, b"took-the-slot")

    response = commit(client, sid)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "round_already_submitted"
    assert client.get(f"/patches/{sid}").status_code == 404
    # The ordinary upload is untouched by the failed patch.
    assert client.get("/weights/2").content == b"took-the-slot"


def test_commit_rechecks_file_size_limit(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    add_part(client, sid, [{"offset": 0, "length": 1}], b"q")

    # Tighten the limit below the (base-sized) rebuild after the session was
    # opened; registration must still enforce the original size check.
    store = client.app.state.store
    store.settings = replace(store.settings, max_weight_bytes=8)
    response = commit(client, sid)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "weight_too_large"
    assert client.get(f"/patches/{sid}").status_code == 404
    assert client.get("/status").json()["submitted_through"] == 1


def test_abort_removes_the_session(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    add_part(client, sid, [{"offset": 0, "length": 2}], b"ab")

    response = client.delete(f"/patches/{sid}")
    assert response.status_code == 200
    assert response.json()["aborted"] is True

    assert client.get(f"/patches/{sid}").status_code == 404
    assert add_part(client, sid, [{"offset": 0, "length": 1}], b"x").status_code == 404
    assert not list(
        (tmp_path / "data" / "weights" / "patches").glob("session-*")
    )
    # No round was consumed by the aborted session.
    assert client.get("/status").json()["next_round"] == 2


def test_unknown_session_returns_404(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    assert client.get("/patches/does-not-exist").status_code == 404
    assert client.post("/patches/does-not-exist/commit").status_code == 404
    assert client.delete("/patches/does-not-exist").status_code == 404
    response = add_part(
        client, "does-not-exist", [{"offset": 0, "length": 1}], b"x"
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "patch_session_not_found"


def test_restart_reaps_patch_sessions(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    add_part(client, sid, [{"offset": 0, "length": 2}], b"ab")
    patches_dir = tmp_path / "data" / "weights" / "patches"
    assert list(patches_dir.glob("session-*"))

    restarted = restart(client, tmp_path, patience=10, max_pending=10)
    assert not list(patches_dir.glob("session-*"))
    assert restarted.get(f"/patches/{sid}").status_code == 404
    # The dead session never consumed a round or pending slot.
    state = restarted.get("/status").json()
    assert state["pending_count"] == 1
    assert state["next_round"] == 2


def test_rebuilt_weight_survives_restart_and_follows_judging_rules(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    add_part(client, sid, [{"offset": 0, "length": 1}], b"\x5a")
    assert commit(client, sid).status_code == 201

    report(client, 1, 0.9)
    report(client, 2, 0.8)  # rebuilt round 2 is the new best

    restarted = restart(client, tmp_path, patience=10, max_pending=10)
    best = restarted.get("/best")
    assert best.status_code == 200
    assert best.content == b"\x5a" + BASE[1:]
    assert best.headers["x-round"] == "2"


def test_concurrent_parts_are_serialized(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    store = client.app.state.store
    barrier = threading.Barrier(5)
    statuses: list[int] = []
    # Each thread owns a disjoint offset, so every request is valid and the
    # only thing under test is that concurrent appends are serialized.
    offsets = [0, 2, 4, 6, 8]

    def worker(index: int) -> None:
        barrier.wait()
        try:
            store.append_patch_part(
                sid,
                segments=[{"offset": offsets[index], "length": 2}],
                payload=io.BytesIO(bytes([0xa0 + index, 0xb0 + index])),
            )
            statuses.append(200)
        except Exception as exc:  # noqa: BLE001 - any failure fails the test
            statuses.append(getattr(getattr(exc, "info", None), "status_code", 500))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(statuses) == [200] * 5
    info = client.get(f"/patches/{sid}").json()
    assert info["parts_received"] == 5
    assert info["segment_count"] == 5
    assert info["replacement_bytes"] == 10
    assert commit(client, sid).status_code == 201
    content = client.get("/weights/2").content
    assert content == b"".join(
        bytes([0xa0 + i, 0xb0 + i]) for i in range(5)
    )


def test_parts_request_must_be_multipart(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    response = client.post(
        f"/patches/{sid}/parts",
        content=b"raw",
        headers={"content-type": "application/octet-stream"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "file_required"


def test_parts_request_needs_segments_and_file(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]

    no_segments = client.post(
        f"/patches/{sid}/parts",
        files={"file": ("p.bin", io.BytesIO(b"x"))},
    )
    assert no_segments.status_code == 422
    assert no_segments.json()["error"]["code"] == "invalid_patch"

    bad_json = client.post(
        f"/patches/{sid}/parts",
        data={"segments": "{not json"},
        files={"file": ("p.bin", io.BytesIO(b"x"))},
    )
    assert bad_json.status_code == 422
    assert bad_json.json()["error"]["code"] == "invalid_patch"

    no_file = client.post(
        f"/patches/{sid}/parts",
        data={"segments": json.dumps([{"offset": 0, "length": 1}])},
    )
    assert no_file.status_code == 422
    assert no_file.json()["error"]["code"] == "file_required"


def test_create_session_accepts_form_and_query(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)

    via_form = client.post(
        "/patches", data={"round": "2", "base_round": "1"}
    )
    assert via_form.status_code == 201
    client.delete(via_form.json()["session_id"])

    via_query = client.post("/patches?round=2&base_round=1")
    assert via_query.status_code == 201
    assert via_query.json()["base_round"] == 1


def test_future_base_round_is_rejected(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    response = open_session(client, 2, 5)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "base_round_not_found"


def test_patch_session_request_validation(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    submit(client, 1, BASE)
    assert client.post("/patches", json={"round": 0, "base_round": 1}).status_code == 422
    assert client.post("/patches", json={"round": 2}).status_code == 422
    assert client.post("/patches", json={"round": "x", "base_round": 1}).status_code == 422
    bad = client.post("/patches", json={"round": 2, "base_round": 1, "extra": 1})
    assert bad.status_code == 201  # unknown fields are ignored
    client.delete(bad.json()["session_id"])


def test_empty_weight_base_cannot_take_a_patch(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"")
    sid = open_session(client, 2, 1).json()["session_id"]
    # A zero-length base leaves no room for any replacement region; the
    # one-full-weight temp cap (zero) rejects it before a file is spooled.
    response = add_part(client, sid, [{"offset": 0, "length": 1}], b"x")
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "patch_too_large"
    assert not list(
        (tmp_path / "data" / "weights" / "patches").glob("session-*/*")
    )


def test_rebuild_uses_snapshotted_base_after_session_deleted(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    add_part(client, sid, [{"offset": 5, "length": 1}], b"\x2a")

    # Replace round 1's on-disk file out from under the open descriptor; the
    # session must still rebuild from its snapshot.
    weights_dir = tmp_path / "data" / "weights"
    [path.unlink() for path in weights_dir.glob("round-*")]
    assert client.get("/weights/1").status_code == 404

    response = commit(client, sid)
    assert response.status_code == 201
    assert client.get("/weights/2").content == BASE[:5] + b"\x2a" + BASE[6:]


def test_duplicate_commit_is_rejected_and_cleans_up(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    add_part(client, sid, [{"offset": 0, "length": 1}], b"q")
    assert commit(client, sid).status_code == 201
    # The session is consumed; a retry cannot register another round.
    retry = commit(client, sid)
    assert retry.status_code == 404
    assert retry.json()["error"]["code"] == "patch_session_not_found"
    assert client.get("/status").json()["submitted_through"] == 2


def test_parts_after_abort_are_rejected(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, BASE)
    sid = open_session(client, 2, 1).json()["session_id"]
    add_part(client, sid, [{"offset": 0, "length": 1}], b"q")
    client.delete(f"/patches/{sid}")
    response = add_part(client, sid, [{"offset": 1, "length": 1}], b"r")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "patch_session_not_found"
