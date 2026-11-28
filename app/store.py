"""Persistent early-stopping state machine backed by SQLite.

The service tracks exactly one training job.  A round is a training epoch that
submits one weight file; validators download weights and report losses in any
order.  Rounds are judged strictly as a contiguous prefix: round ``r`` is only
decided once every round before it has been decided and ``r`` has a reported
loss.  The first loss reported for a round is the one that counts.

Stopping rule: a round can only become the new best when its loss is strictly
lower than the current best.  As soon as ``patience`` consecutive decided
rounds fail to improve the best, the job stops at the last of those rounds.
Weights belonging to rounds after the stop point are removed and, among judged
rounds, only the best weight is retained.
"""

from __future__ import annotations

import math
import os
import shutil
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from .config import Settings

# Streaming granularity for weight uploads, patch parts and rebuilds.
CHUNK_SIZE = 1024 * 1024


def _utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


@dataclass(frozen=True)
class OpenedWeight:
    """A weight file with an open handle, safe to stream to a client.

    The handle is opened while the store lock is held, so a concurrent
    judgment that discards the file cannot break an in-flight download: on
    POSIX the open descriptor keeps serving the data after the unlink.
    """

    round: int
    file: BinaryIO
    size: int
    filename: str
    meta: dict[str, Any]


@dataclass(frozen=True)
class ErrorInfo:
    status_code: int
    code: str
    message: str
    extra: dict[str, Any]


@dataclass(frozen=True)
class PatchPart:
    """One uploaded patch chunk: contiguous, non-overlapping segments."""

    index: int
    path: Path
    segments: tuple[tuple[int, int], ...]
    replacement_bytes: int


@dataclass
class PatchSession:
    """An in-progress differential rebuild of one round's weight.

    The base file handle is opened while the global lock is held, so a judgment
    that discards the base weight mid-session cannot break the rebuild: on
    POSIX the open descriptor keeps serving data after the unlink.  All state
    lives only in memory, so a crash/restart simply abandons every session and
    reaps its temporary files.
    """

    session_id: str
    target_round: int
    base_round: int
    base_size: int
    base_file: BinaryIO
    session_dir: Path
    parts: list[PatchPart] = field(default_factory=list)
    part_lock: threading.Lock = field(default_factory=threading.Lock)
    finished: bool = False
    created_at: str = field(default_factory=_utcnow)


class EarlyStopError(Exception):
    """A business-rule violation that becomes an HTTP error."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        **extra: Any,
    ) -> None:
        super().__init__(message)
        self.info = ErrorInfo(status_code, code, message, extra)


class EarlyStopStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.data_dir = settings.data_dir
        self.weights_dir = self.data_dir / "weights"
        # One directory per open patch session, holding its part files and the
        # in-progress rebuild; the registry itself is intentionally in memory.
        self.patches_dir = self.weights_dir / "patches"
        self.db_path = self.data_dir / "early_stop.sqlite3"
        self._lock = threading.RLock()
        self._sessions: dict[str, PatchSession] = {}
        self.initialize()

    # ------------------------------------------------------------------ setup

    def initialize(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.patches_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS job (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    best_round INTEGER,
                    best_loss REAL,
                    last_decided_round INTEGER NOT NULL DEFAULT 0,
                    stop_round INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rounds (
                    round INTEGER PRIMARY KEY,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'decided')),
                    loss REAL,
                    weight_path TEXT,
                    original_filename TEXT,
                    content_type TEXT,
                    submitted_at TEXT NOT NULL,
                    reported_at TEXT,
                    decided_at TEXT
                );
                """
            )
            now = _utcnow()
            conn.execute(
                """
                INSERT OR IGNORE INTO job
                    (id, best_round, best_loss, last_decided_round,
                     stop_round, created_at, updated_at)
                VALUES (1, NULL, NULL, 0, NULL, ?, ?)
                """,
                (now, now),
            )
        self._recover_files()
        self._resume_decisions()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            finally:
                conn.close()
            raise
        else:
            try:
                conn.execute("COMMIT")
            finally:
                conn.close()

    # -------------------------------------------------------------- recovery

    def _recover_files(self) -> None:
        """Make the weight store agree with the database after a restart.

        The database is the source of truth: rounds after the stop point and
        weights that lost to the best are dropped, and any weight file the
        database does not reference is an orphan from a crashed upload.
        """
        orphan_candidates: list[Path] = []
        # Patch sessions are held in memory, so every session directory left
        # behind by a crashed or restarted process is dead before recovery runs.
        for stale_dir in self.patches_dir.glob("session-*"):
            shutil.rmtree(stale_dir, ignore_errors=True)
        with self._lock, self._transaction() as conn:
            job = self._job(conn)
            stop_round = job["stop_round"]
            if stop_round is not None:
                rows = conn.execute(
                    "SELECT weight_path FROM rounds WHERE round > ?",
                    (stop_round,),
                ).fetchall()
                orphan_candidates.extend(
                    path
                    for path in (_path_or_none(row["weight_path"]) for row in rows)
                    if path is not None
                )
                # Rounds after the stop point no longer exist.
                conn.execute("DELETE FROM rounds WHERE round > ?", (stop_round,))

            for row in conn.execute(
                """
                SELECT round, weight_path FROM rounds
                WHERE status = 'decided' AND weight_path IS NOT NULL
                """
            ).fetchall():
                if row["round"] == job["best_round"]:
                    continue
                path = _path_or_none(row["weight_path"])
                if path is not None:
                    orphan_candidates.append(path)
                conn.execute(
                    "UPDATE rounds SET weight_path = NULL WHERE round = ?",
                    (row["round"],),
                )

            referenced = {
                str(Path(row["weight_path"]))
                for row in conn.execute(
                    "SELECT weight_path FROM rounds WHERE weight_path IS NOT NULL"
                )
            }
            conn.execute(
                "UPDATE job SET updated_at = ? WHERE id = 1", (_utcnow(),)
            )

        for path in self.weights_dir.glob("round-*"):
            if str(path) not in referenced:
                orphan_candidates.append(path)
        # A process restart means every temporary upload is dead.
        orphan_candidates.extend(self.weights_dir.glob(".upload-*"))
        for path in set(orphan_candidates):
            _unlink(path)

    def _resume_decisions(self) -> None:
        """Finish judging rounds whose losses were already reported.

        Decisions are written in the same transaction as the loss report, so
        this is normally a no-op.  Running it anyway keeps an existing database
        that was stopped mid-flight usable after a restart.
        """
        with self._lock, self._transaction() as conn:
            job = self._job(conn)
            if job["stop_round"] is not None:
                return
            ready = conn.execute(
                """
                SELECT 1 FROM rounds
                WHERE status = 'pending' AND loss IS NOT NULL
                LIMIT 1
                """
            ).fetchone()
            if ready is None:
                return
            deleted: list[Path] = []
            self._decide_ready_rounds(conn, deleted)
        for path in set(deleted):
            _unlink(path)

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _job(conn: sqlite3.Connection) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM job WHERE id = 1").fetchone()
        assert row is not None
        return row

    def _pending_count(self, conn: sqlite3.Connection) -> int:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM rounds WHERE status = 'pending'"
            ).fetchone()[0]
        )

    def _submitted_through(self, conn: sqlite3.Connection) -> int:
        return int(
            conn.execute("SELECT COALESCE(MAX(round), 0) FROM rounds").fetchone()[0]
        )

    @staticmethod
    def _best_json(job: sqlite3.Row) -> dict[str, Any] | None:
        if job["best_round"] is None:
            return None
        return {
            "round": int(job["best_round"]),
            "loss": float(job["best_loss"]),
            "download_url": "/best",
        }

    def _state(
        self,
        job: sqlite3.Row,
        pending_count: int,
        submitted_through: int,
    ) -> dict[str, Any]:
        stopped = job["stop_round"] is not None
        if stopped:
            state = "stopped"
        elif pending_count >= self.settings.max_pending:
            state = "waiting_for_slot"
        else:
            state = "running"

        return {
            "state": state,
            # ``can_continue`` answers "should training keep going at all?"
            "can_continue": not stopped,
            # ``can_submit`` answers "will an upload be accepted right now?"
            "can_submit": state == "running",
            "needs_slot": state == "waiting_for_slot",
            "stopped": stopped,
            "next_round": None if stopped else submitted_through + 1,
            "submitted_through": submitted_through,
            "pending_count": pending_count,
            "max_pending": self.settings.max_pending,
            "patience": self.settings.patience,
            "last_decided_round": int(job["last_decided_round"]),
            "best_round": job["best_round"],
            "best_loss": job["best_loss"],
            "best": self._best_json(job),
            "stop_round": job["stop_round"],
            "earliest_stop_round": job["stop_round"],
        }

    def _snapshot_locked(self, conn: sqlite3.Connection) -> dict[str, Any]:
        job = self._job(conn)
        return self._state(
            job, self._pending_count(conn), self._submitted_through(conn)
        )

    # -------------------------------------------------------------- commands

    def check_admission(
        self,
        round_number: int | None = None,
        *,
        expected_round: int | None = None,
    ) -> dict[str, Any]:
        """Raise the same errors ``submit`` would, without storing anything.

        The HTTP layer calls this before reading an upload body so a certain
        rejection does not require receiving a multi-megabyte file.
        ``expected_round`` lets a caller that already read a form field supply
        the round it found there.
        """
        with self._lock, self._connect() as conn:
            requested = round_number if round_number is not None else expected_round
            self._admission_locked(conn, requested)
            return self._snapshot_locked(conn)

    def _admission_locked(
        self, conn: sqlite3.Connection, round_number: int | None
    ) -> int:
        """The stop/order/pending checks shared by uploads and patch sessions.

        Returns the round that would be registered.  Callers hold the global
        lock and an open connection; nothing here mutates state.
        """
        job = self._job(conn)
        stop_round = job["stop_round"]
        if stop_round is not None:
            raise EarlyStopError(
                409,
                "stopped",
                "the job has stopped; no more weights are accepted",
                earliest_stop_round=int(stop_round),
            )

        submitted_through = self._submitted_through(conn)
        expected = submitted_through + 1
        target_round = expected if round_number is None else round_number
        if target_round != expected:
            self._raise_order_error(target_round, expected, submitted_through)

        pending_count = self._pending_count(conn)
        if pending_count >= self.settings.max_pending:
            raise EarlyStopError(
                429,
                "pending_limit_reached",
                "too many weights are waiting for judgment",
                pending_count=pending_count,
                max_pending=self.settings.max_pending,
                expected_round=expected,
            )
        return target_round

    @staticmethod
    def _raise_order_error(
        target: int, expected: int, submitted_through: int
    ) -> None:
        if target < expected:
            # Never lose an already uploaded weight to a retry.
            raise EarlyStopError(
                409,
                "round_already_submitted",
                f"round {target} has already been submitted; "
                f"submit round {expected} next",
                expected_round=expected,
                submitted_through=submitted_through,
            )
        raise EarlyStopError(
            409,
            "out_of_order",
            f"round {target} cannot be submitted before round {expected}",
            expected_round=expected,
            submitted_through=submitted_through,
        )

    def submit(
        self,
        *,
        round_number: int | None,
        temp_path: Path,
        original_filename: str | None,
        content_type: str | None,
    ) -> dict[str, Any]:
        """Persist an uploaded weight for one round.

        When ``round_number`` is ``None`` the next expected round is used, which
        is what a trainer that submits rounds in order needs.  ``temp_path`` has
        already been written by the caller; it is moved into the weight store
        only once every admission check passes.
        """
        target_round: int | None = None
        try:
            with self._lock, self._transaction() as conn:
                target_round = self._admission_locked(conn, round_number)

                final_path = self.weights_dir / (
                    f"round-{target_round:08d}-{uuid.uuid4().hex}"
                    f"{_safe_suffix(original_filename)}"
                )
                os.replace(temp_path, final_path)
                try:
                    conn.execute(
                        """
                        INSERT INTO rounds
                            (round, status, loss, weight_path,
                             original_filename, content_type, submitted_at)
                        VALUES (?, 'pending', NULL, ?, ?, ?, ?)
                        """,
                        (
                            target_round,
                            str(final_path),
                            original_filename,
                            content_type,
                            _utcnow(),
                        ),
                    )
                    conn.execute(
                        "UPDATE job SET updated_at = ? WHERE id = 1",
                        (_utcnow(),),
                    )
                except sqlite3.IntegrityError:
                    # Another process claimed this round between our checks.
                    _unlink(final_path)
                    raise EarlyStopError(
                        409,
                        "round_already_submitted",
                        f"round {target_round} has already been submitted",
                        expected_round=target_round + 1,
                    ) from None
                except BaseException:
                    _unlink(final_path)
                    raise

                snapshot = self._snapshot_locked(conn)

            snapshot["accepted"] = True
            snapshot["round"] = target_round
            return snapshot
        finally:
            # The caller hands ownership of the temporary file to us.
            _unlink(temp_path)

    # -------------------------------------------------------------- patches

    def create_patch_session(
        self, *, round_number: int, base_round: int
    ) -> dict[str, Any]:
        """Reserve a differential rebuild of ``round_number`` from a base round.

        Admission is checked with the same rules as a normal upload (stop
        state, round order, pending limit), but no round row and no pending
        slot is consumed until the rebuilt weight is registered.  The base
        weight must still be downloadable right now; its file handle is opened
        here and kept for the whole session, so a later judgment that discards
        the base round does not stop the rebuild.
        """
        with self._lock, self._connect() as conn:
            self._admission_locked(conn, round_number)
            if base_round == round_number:
                raise EarlyStopError(
                    422,
                    "invalid_patch",
                    "the base round must be a different, already stored round",
                    round=round_number,
                    base_round=base_round,
                )
            row = conn.execute(
                "SELECT * FROM rounds WHERE round = ?", (base_round,)
            ).fetchone()
            if row is None:
                raise EarlyStopError(
                    404,
                    "base_round_not_found",
                    f"round {base_round} has not been submitted",
                    base_round=base_round,
                )
            base_path = _path_or_none(row["weight_path"])
            try:
                base_handle = open(base_path, "rb") if base_path is not None else None
            except OSError:
                base_handle = None
            if base_handle is None:
                raise EarlyStopError(
                    404,
                    "base_weight_unavailable",
                    "the base weight is no longer retained; choose another base",
                    base_round=base_round,
                )
            try:
                base_size = os.fstat(base_handle.fileno()).st_size
                session_id = uuid.uuid4().hex
                session_dir = self.patches_dir / f"session-{session_id}"
                session_dir.mkdir(parents=True, exist_ok=False)
            except BaseException:
                base_handle.close()
                raise

            session = PatchSession(
                session_id=session_id,
                target_round=round_number,
                base_round=base_round,
                base_size=base_size,
                base_file=base_handle,
                session_dir=session_dir,
            )
            self._sessions[session_id] = session
            info = self._session_info_locked(session)
            info["max_part_bytes"] = base_size
            return info

    def append_patch_part(
        self,
        session_id: str,
        *,
        segments: list[dict[str, int]],
        payload: BinaryIO,
    ) -> dict[str, Any]:
        """Append one multipart chunk of a patch session.

        ``segments`` is the ordered list of ``{"offset", "length"}`` regions
        carried by this request, and ``payload`` streams their replacement
        bytes in that order.  Offsets are strictly increasing within one part;
        different parts may arrive in any order as long as all regions are
        mutually disjoint and inside the base.  The spooled part never grows
        past one full base weight, and the accumulated parts are bounded by
        one base weight as well.
        """
        session = self._require_session(session_id)
        # Local shape and size validation is safe without the session lock.
        normalized, expected = self._parse_segments(session, segments)

        pending_path = session.session_dir / f"part-pending-{uuid.uuid4().hex}"
        written = 0
        try:
            with open(pending_path, "xb") as out:
                while True:
                    chunk = payload.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > expected:
                        raise EarlyStopError(
                            422,
                            "invalid_patch",
                            "payload has more bytes than the segments "
                            "declare",
                            declared_bytes=expected,
                            received_bytes=written,
                        )
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
        except BaseException:
            _unlink(pending_path)
            raise
        if written != expected:
            _unlink(pending_path)
            raise EarlyStopError(
                422,
                "invalid_patch",
                "payload size does not match the declared segments",
                declared_bytes=expected,
                received_bytes=written,
            )

        # Overlap against every already accepted region is decided atomically;
        # only then does the spooled file receive its permanent part number.
        with session.part_lock:
            if session.finished:
                _unlink(pending_path)
                raise EarlyStopError(
                    409,
                    "patch_session_closed",
                    "this patch session has already been committed or aborted",
                    session_id=session_id,
                )
            # All accepted regions are disjoint, so their lengths sum to the
            # live temp footprint; reject once this part would push the total
            # past one full base weight of temporary data.
            used = sum(
                length
                for part in session.parts
                for _, length in part.segments
            )
            if used + expected > session.base_size:
                _unlink(pending_path)
                raise EarlyStopError(
                    413,
                    "patch_too_large",
                    "the accumulated patch parts exceed one full weight size",
                    limit=session.base_size,
                    replacement_bytes=used + expected,
                )
            accepted = [
                region
                for part in session.parts
                for region in part.segments
            ]
            for offset, length in normalized:
                end = offset + length
                for other_offset, other_length in accepted:
                    other_end = other_offset + other_length
                    if offset < other_end and other_offset < end:
                        _unlink(pending_path)
                        raise EarlyStopError(
                            422,
                            "invalid_patch",
                            "a segment overlaps a region from another "
                            "patch part",
                        )

            final_path = session.session_dir / f"part-{len(session.parts):06d}"
            os.replace(pending_path, final_path)
            session.parts.append(
                PatchPart(
                    index=len(session.parts),
                    path=final_path,
                    segments=tuple(normalized),
                    replacement_bytes=written,
                )
            )
            return self._session_info(session)

    def _parse_segments(
        self, session: PatchSession, segments: list[dict[str, int]]
    ) -> tuple[list[tuple[int, int]], int]:
        """Validate one request's segment shape without touching session state.

        Within a single part offsets must be strictly increasing and
        non-overlapping.  Parts themselves may arrive in any order; cross-part
        overlap is rejected atomically when the part is published.
        """
        if not isinstance(segments, list) or not segments:
            raise EarlyStopError(
                422,
                "invalid_patch",
                "each patch part needs a non-empty segments list",
            )
        normalized: list[tuple[int, int]] = []
        declared_total = 0
        previous_end = 0
        for item in segments:
            if not isinstance(item, dict):
                raise EarlyStopError(
                    422, "invalid_patch", "each segment must be an object"
                )
            offset = item.get("offset")
            length = item.get("length")
            # bool is an int subclass; reject it explicitly.
            if not _is_plain_int(offset) or not _is_plain_int(length):
                raise EarlyStopError(
                    422,
                    "invalid_patch",
                    "segment offset and length must be integers",
                    segment=item,
                )
            if offset < 0 or length <= 0:
                raise EarlyStopError(
                    422,
                    "invalid_patch",
                    "segments need a non-negative offset and positive length",
                    segment=item,
                )
            if offset < previous_end:
                raise EarlyStopError(
                    422,
                    "invalid_patch",
                    "segments inside one part must use strictly increasing, "
                    "non-overlapping offsets",
                )
            previous_end = offset + length
            normalized.append((offset, length))
            declared_total += length

        # The per-request temp-file cap is enforced before spooling and before
        # the base-bounds shape check, so an oversized request returns 413.
        if declared_total > session.base_size:
            raise EarlyStopError(
                413,
                "patch_too_large",
                "the replacement bytes in this request exceed one full "
                "weight size",
                limit=session.base_size,
                replacement_bytes=declared_total,
            )
        for offset, length in normalized:
            if offset + length > session.base_size:
                raise EarlyStopError(
                    422,
                    "invalid_patch",
                    "a segment reaches past the end of the base weight",
                    base_size=session.base_size,
                    segment={"offset": offset, "length": length},
                )
        return normalized, declared_total

    def commit_patch(
        self,
        session_id: str,
        *,
        original_filename: str | None = None,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        """Rebuild the weight from base + patch and register it as a new round.

        Rebuilding streams the open base descriptor and the spooled parts
        without the global store lock, so loss reports keep being processed.
        Registration goes through the exact admission checks of ``submit``;
        any invalid patch, rebuild failure or rejected submission cleans up
        every temporary file of the session and consumes no round or slot.
        """
        session = self._require_session(session_id)
        with session.part_lock:
            if session.finished:
                raise EarlyStopError(
                    409,
                    "patch_session_closed",
                    "this patch session has already been committed or aborted",
                    session_id=session_id,
                )
            if not session.parts:
                self._discard_session(session)
                raise EarlyStopError(
                    422,
                    "invalid_patch",
                    "a patch needs at least one non-empty segment",
                    session_id=session_id,
                )
            session.finished = True

        rebuilt_path = session.session_dir / "rebuilt.weight"
        try:
            self._rebuild(session, rebuilt_path)
            limit = self.settings.max_weight_bytes
            if limit is not None and rebuilt_path.stat().st_size > limit:
                raise EarlyStopError(
                    413,
                    "weight_too_large",
                    f"rebuilt weight exceeds the {limit} byte limit",
                    limit=limit,
                )
            result = self.submit(
                round_number=session.target_round,
                temp_path=rebuilt_path,
                original_filename=original_filename,
                content_type=content_type,
            )
        except BaseException:
            self._discard_session(session)
            raise
        # submit() either moved the rebuild into the weight store or removed
        # the temp file itself; reap the rest of the session.
        self._discard_session(session)
        return result

    def abort_patch(self, session_id: str) -> dict[str, Any]:
        """Discard a patch session and all of its temporary files."""
        session = self._require_session(session_id)
        with session.part_lock:
            session.finished = True
        info = self._session_info(session)
        self._discard_session(session)
        info["aborted"] = True
        return info

    def patch_session_info(self, session_id: str) -> dict[str, Any]:
        return self._session_info(self._require_session(session_id))

    def _require_session(self, session_id: str) -> PatchSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise EarlyStopError(
                404,
                "patch_session_not_found",
                "unknown or already finished patch session",
                session_id=session_id,
            )
        return session

    def _discard_session(self, session: PatchSession) -> None:
        with self._lock:
            self._sessions.pop(session.session_id, None)
        try:
            session.base_file.close()
        except OSError:
            pass
        # Part files may already have been consumed by a successful rebuild,
        # so try a plain rmdir first and only recurse when something remains.
        try:
            session.session_dir.rmdir()
        except OSError:
            shutil.rmtree(session.session_dir, ignore_errors=True)

    def _rebuild(self, session: PatchSession, dest: Path) -> None:
        """Stream base bytes with patch replacements into ``dest``.

        One ordered pass over the base descriptor and the part files keeps the
        on-disk peak at one part set plus one rebuilt weight, i.e. no more
        than one full weight of temporary data.  Part files are unlinked as
        soon as they have been consumed.
        """
        ordered: list[tuple[int, int, PatchPart]] = []
        for part in session.parts:
            for offset, length in part.segments:
                ordered.append((offset, length, part))
        ordered.sort(key=lambda entry: entry[0])
        # Parts may arrive in any order, so re-validate the global shape here.
        cursor = 0
        for offset, length, _ in ordered:
            if offset < cursor:
                raise EarlyStopError(
                    422,
                    "invalid_patch",
                    "patch segments overlap and cannot be rebuilt",
                )
            cursor = offset + length
        if cursor > session.base_size:
            raise EarlyStopError(
                422,
                "invalid_patch",
                "a segment reaches past the end of the base weight",
                base_size=session.base_size,
            )

        base = session.base_file
        base.seek(0)
        position = 0
        try:
            with open(dest, "xb") as out:
                # Each part file is opened once and read strictly in its own
                # segment order; ``ordered`` only decides when those bytes are
                # spliced into the globally sorted rebuild.
                handles = {
                    part.path: open(part.path, "rb") for part in session.parts
                }
                try:
                    for offset, length, part in ordered:
                        # Copy the unchanged run of base bytes preceding this
                        # region, jump past the replaced region, then splice
                        # the next ``length`` bytes of this part's own stream.
                        _copy_exact(base, out, offset - position)
                        base.seek(offset + length)
                        _copy_exact(handles[part.path], out, length)
                        position = offset + length
                finally:
                    for handle in handles.values():
                        handle.close()
                # Tail of the base weight after the last patched region.
                _copy_exact(base, out, session.base_size - position)
                out.flush()
                os.fsync(out.fileno())
        except BaseException:
            _unlink(dest)
            for part in session.parts:
                _unlink(part.path)
            raise

        # Every part was read; drop them to keep the temp footprint bounded.
        for part in session.parts:
            _unlink(part.path)

        final_size = dest.stat().st_size
        if final_size != session.base_size:
            _unlink(dest)
            raise EarlyStopError(
                500,
                "patch_rebuild_failed",
                "the rebuilt weight does not match the base weight size",
                expected_size=session.base_size,
                actual_size=final_size,
            )

    def _session_info(
        self, session: PatchSession
    ) -> dict[str, Any]:
        with self._lock:
            return self._session_info_locked(session)

    @staticmethod
    def _session_info_locked(session: PatchSession) -> dict[str, Any]:
        replacement_bytes = sum(part.replacement_bytes for part in session.parts)
        return {
            "session_id": session.session_id,
            "round": session.target_round,
            "base_round": session.base_round,
            "base_size": session.base_size,
            "parts_received": len(session.parts),
            "replacement_bytes": replacement_bytes,
            "segment_count": sum(len(part.segments) for part in session.parts),
            "finished": session.finished,
            "created_at": session.created_at,
        }

    def report_loss(self, round_number: int, loss: float) -> dict[str, Any]:
        """Record the first reported loss for a round and judge what is ready."""
        if not math.isfinite(loss):
            raise EarlyStopError(422, "invalid_loss", "loss must be a finite number")

        deleted_paths: list[Path] = []
        with self._lock, self._transaction() as conn:
            job = self._job(conn)
            stop_round = job["stop_round"]
            if stop_round is not None and round_number > stop_round:
                raise EarlyStopError(
                    409,
                    "stopped",
                    "the job stopped before this round; its weight was removed",
                    earliest_stop_round=int(stop_round),
                )

            row = conn.execute(
                "SELECT * FROM rounds WHERE round = ?", (round_number,)
            ).fetchone()
            if row is None:
                raise EarlyStopError(
                    404,
                    "round_not_found",
                    f"round {round_number} has not been submitted",
                )

            if row["status"] == "decided":
                accepted = False
                duplicate_reason = "already_decided"
            elif row["loss"] is not None:
                accepted = False
                duplicate_reason = "already_reported"
            else:
                accepted = True
                duplicate_reason = None
                conn.execute(
                    """
                    UPDATE rounds SET loss = ?, reported_at = ?
                    WHERE round = ? AND status = 'pending' AND loss IS NULL
                    """,
                    (float(loss), _utcnow(), round_number),
                )
                self._decide_ready_rounds(conn, deleted_paths)

            snapshot = self._snapshot_locked(conn)
            recorded_loss = float(row["loss"]) if row["loss"] is not None else None

        for path in set(deleted_paths):
            _unlink(path)

        snapshot["accepted"] = accepted
        snapshot["round"] = round_number
        snapshot["loss"] = float(loss) if accepted else recorded_loss
        if duplicate_reason is not None:
            snapshot["duplicate_reason"] = duplicate_reason
        return snapshot

    def _decide_ready_rounds(
        self, conn: sqlite3.Connection, deleted_paths: list[Path]
    ) -> None:
        """Judge the longest contiguous prefix of rounds with reported losses."""
        job = self._job(conn)
        last_decided = int(job["last_decided_round"])
        best_round = job["best_round"]
        best_loss = job["best_loss"]
        stop_round = job["stop_round"]
        now = _utcnow()

        while stop_round is None:
            next_round = last_decided + 1
            row = conn.execute(
                "SELECT * FROM rounds WHERE round = ?", (next_round,)
            ).fetchone()
            if row is None or row["loss"] is None:
                break

            score = float(row["loss"])
            new_best = best_loss is None or score < float(best_loss)
            path = _path_or_none(row["weight_path"])

            if new_best:
                if best_round is not None:
                    previous = conn.execute(
                        "SELECT weight_path FROM rounds WHERE round = ?",
                        (best_round,),
                    ).fetchone()
                    if previous is not None:
                        previous_path = _path_or_none(previous["weight_path"])
                        if previous_path is not None:
                            deleted_paths.append(previous_path)
                        conn.execute(
                            "UPDATE rounds SET weight_path = NULL WHERE round = ?",
                            (best_round,),
                        )
                best_round = next_round
                best_loss = score
            else:
                if path is not None:
                    deleted_paths.append(path)
                conn.execute(
                    "UPDATE rounds SET weight_path = NULL WHERE round = ?",
                    (next_round,),
                )

            conn.execute(
                """
                UPDATE rounds
                SET status = 'decided', decided_at = ?, weight_path = ?
                WHERE round = ?
                """,
                (
                    now,
                    str(path) if new_best and path is not None else None,
                    next_round,
                ),
            )
            last_decided = next_round

            if (
                best_loss is not None
                and next_round - int(best_round) >= self.settings.patience
            ):
                stop_round = next_round
                # Weights for rounds after the stop point are no longer valid.
                for stale in conn.execute(
                    "SELECT weight_path FROM rounds WHERE round > ?",
                    (stop_round,),
                ).fetchall():
                    stale_path = _path_or_none(stale["weight_path"])
                    if stale_path is not None:
                        deleted_paths.append(stale_path)
                conn.execute("DELETE FROM rounds WHERE round > ?", (stop_round,))
                break

        conn.execute(
            """
            UPDATE job
            SET best_round = ?, best_loss = ?, last_decided_round = ?,
                stop_round = ?, updated_at = ?
            WHERE id = 1
            """,
            (best_round, best_loss, last_decided, stop_round, now),
        )

    # --------------------------------------------------------------- queries

    def status(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            return self._snapshot_locked(conn)

    def stop_info(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            job = self._job(conn)
            stopped = job["stop_round"] is not None
            best = self._best_json(job)
            return {
                "stopped": stopped,
                "stop_round": int(job["stop_round"]) if stopped else None,
                "earliest_stop_round": (
                    int(job["stop_round"]) if stopped else None
                ),
                "trigger_round": int(job["stop_round"]) if stopped else None,
                "best": best,
                "best_weight_available": self._best_path_locked(conn) is not None,
                "max_pending": self.settings.max_pending,
                "patience": self.settings.patience,
                "last_decided_round": int(job["last_decided_round"]),
            }

    def list_pending(self, include_reported: bool = True) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            job = self._job(conn)
            condition = "" if include_reported else " AND loss IS NULL"
            rows = conn.execute(
                f"""
                SELECT * FROM rounds
                WHERE status = 'pending'{condition}
                ORDER BY round
                """
            ).fetchall()
            weights = [
                {
                    "round": int(row["round"]),
                    "loss": (
                        float(row["loss"]) if row["loss"] is not None else None
                    ),
                    "reported": row["loss"] is not None,
                    "download_url": f"/weights/{int(row['round'])}",
                    "original_filename": row["original_filename"],
                    "submitted_at": row["submitted_at"],
                }
                for row in rows
            ]
            return {
                "weights": weights,
                "pending_count": self._pending_count(conn),
                "max_pending": self.settings.max_pending,
                "stop_round": job["stop_round"],
            }

    def stored_weight(self, round_number: int) -> OpenedWeight:
        with self._lock, self._connect() as conn:
            job = self._job(conn)
            row = conn.execute(
                "SELECT * FROM rounds WHERE round = ?", (round_number,)
            ).fetchone()
            if row is None:
                if job["stop_round"] is not None and round_number > int(
                    job["stop_round"]
                ):
                    raise EarlyStopError(
                        404,
                        "weight_discarded",
                        "the job stopped; this weight was removed",
                        earliest_stop_round=int(job["stop_round"]),
                    )
                raise EarlyStopError(
                    404,
                    "round_not_found",
                    f"round {round_number} has not been submitted",
                )
            return self._open_row(row, round_number)

    def _open_row(
        self,
        row: sqlite3.Row,
        round_number: int,
        meta: dict[str, Any] | None = None,
    ) -> OpenedWeight:
        path = _path_or_none(row["weight_path"])
        handle = _open_quietly(path)
        if handle is None:
            raise EarlyStopError(
                404,
                "weight_discarded",
                "the weight for this round is no longer retained",
                round=round_number,
                status=row["status"],
            )
        try:
            size = os.fstat(handle.fileno()).st_size
        except OSError:
            handle.close()
            raise EarlyStopError(
                500, "weight_file_missing", "the stored weight cannot be read"
            )
        return OpenedWeight(
            round=int(row["round"]),
            file=handle,
            size=size,
            filename=row["original_filename"]
            or f"round-{round_number}{path.suffix}",
            meta=meta or {},
        )

    def _best_path_locked(self, conn: sqlite3.Connection) -> Path | None:
        job = self._job(conn)
        if job["best_round"] is None:
            return None
        row = conn.execute(
            "SELECT weight_path FROM rounds WHERE round = ?",
            (job["best_round"],),
        ).fetchone()
        if row is None:
            return None
        path = _path_or_none(row["weight_path"])
        return path if path is not None and path.is_file() else None

    def best_weight(self, upto_round: int | None = None) -> OpenedWeight:
        with self._lock, self._connect() as conn:
            job = self._job(conn)
            if job["best_round"] is None:
                raise EarlyStopError(
                    404, "no_best_weight", "no round has been decided yet"
                )
            best_round = int(job["best_round"])
            if upto_round is not None and best_round > upto_round:
                raise EarlyStopError(
                    404,
                    "no_best_weight_at_or_before_round",
                    "only the overall best weight is retained",
                    best_round=best_round,
                    requested_upto_round=upto_round,
                    stop_round=job["stop_round"],
                )
            row = conn.execute(
                "SELECT * FROM rounds WHERE round = ?", (best_round,)
            ).fetchone()
            if row is None:
                raise EarlyStopError(
                    500,
                    "weight_file_missing",
                    "the stored best weight file is missing",
                )
            meta = {
                "best_round": best_round,
                "best_loss": float(job["best_loss"]),
                "stop_round": job["stop_round"],
            }
            opened = self._open_row(row, best_round, meta)
            if row["original_filename"] is None:
                opened = OpenedWeight(
                    round=opened.round,
                    file=opened.file,
                    size=opened.size,
                    filename=f"best-round-{best_round}{_path_or_none(row['weight_path']).suffix}",
                    meta=meta,
                )
            return opened


# ------------------------------------------------------------------ utilities


def _path_or_none(raw: Any) -> Path | None:
    if raw is None:
        return None
    return Path(str(raw))


def _open_quietly(path: Path | None) -> BinaryIO | None:
    if path is None:
        return None
    try:
        return open(path, "rb")
    except OSError:
        return None


def _is_plain_int(value: Any) -> bool:
    """``True`` for real integers only (``bool`` is rejected)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _copy_exact(source: BinaryIO, dest: BinaryIO, count: int) -> None:
    """Copy exactly ``count`` bytes between two open file objects."""
    remaining = count
    while remaining > 0:
        chunk = source.read(min(CHUNK_SIZE, remaining))
        if not chunk:
            raise EarlyStopError(
                500,
                "patch_rebuild_failed",
                "a stream ended before the expected number of bytes was read",
                expected_bytes=count,
            )
        dest.write(chunk)
        remaining -= len(chunk)


def _unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _safe_suffix(filename: str | None) -> str:
    if not filename:
        return ""
    suffix = Path(filename).suffix
    cleaned = "".join(ch for ch in suffix if ch.isalnum() or ch == ".")
    return cleaned[:20]
