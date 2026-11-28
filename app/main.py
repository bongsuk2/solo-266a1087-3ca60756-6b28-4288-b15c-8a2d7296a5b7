"""HTTP API for the early-stopping service.

One service instance tracks one training job:

* trainers upload one weight file per round, strictly in round order;
* validators download pending weights and report losses in any order;
* a round is judged once all earlier rounds are judged and it has a reported
  loss, with the first report for a round being the one that counts;
* ``PATIENCE`` consecutive judged rounds without a new best stop the job;
  weights for rounds after the stop round are removed and, among judged
  rounds, only the best weight is kept.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import quote

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from .config import Settings
from .store import EarlyStopError, EarlyStopStore, OpenedWeight

CHUNK_SIZE = 1024 * 1024
ROUND_KEYS = ("round", "round_number", "epoch", "step", "index")
LOSS_KEYS = ("loss", "value", "val_loss", "validation_loss")
FILE_FIELDS = ("file", "weight", "weights", "checkpoint", "model")


class LossReport(BaseModel):
    """A validator's loss report for one round."""

    model_config = ConfigDict(extra="ignore")

    round: int = Field(..., ge=1, description="Round the weight belongs to.")
    loss: float = Field(
        ..., allow_inf_nan=False, description="Validation loss for that round."
    )


class HealthResponse(BaseModel):
    status: str


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or Settings.from_env()
    store = EarlyStopStore(resolved)
    app = FastAPI(
        title="Training early stopping",
        version="1.0.0",
        description=(
            "Early stopping for a single training job. Trainers submit weights "
            "in round order; validators report losses out of order; judged "
            "rounds form a contiguous prefix."
        ),
    )
    app.state.settings = resolved
    app.state.store = store

    # ------------------------------------------------------------ error shape

    @app.exception_handler(EarlyStopError)
    async def _on_early_stop_error(
        request: Request, exc: EarlyStopError
    ) -> JSONResponse:
        info = exc.info
        body: dict[str, Any] = {"code": info.code, "message": info.message}
        body.update(info.extra)
        return JSONResponse(status_code=info.status_code, content={"error": body})

    @app.exception_handler(RequestValidationError)
    async def _on_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "invalid_request",
                    "message": "request validation failed",
                    "details": _safe_errors(exc),
                }
            },
        )

    # -------------------------------------------------------------- lifecycle

    @app.get("/healthz", response_model=HealthResponse, tags=["ops"])
    def healthz() -> HealthResponse:
        """Liveness probe."""
        return HealthResponse(status="ok")

    # ---------------------------------------------------------------- trainer

    @app.get("/status", tags=["trainer"])
    def training_status() -> dict[str, Any]:
        """Report whether training can continue, must wait, or has stopped.

        ``state`` is ``running`` (submit the next round), ``waiting_for_slot``
        (too many weights are pending judgment) or ``stopped``.  ``can_submit``
        mirrors that decision, ``next_round`` is the round a trainer should
        submit next, and ``stop_round`` is set once the job has stopped.
        """
        return store.status()

    @app.post("/weights", status_code=201, tags=["trainer"])
    async def submit_weight(
        request: Request,
        round_query: int | None = Query(
            default=None,
            alias="round",
            ge=1,
            description="Round number; defaults to the next expected round.",
        ),
    ) -> dict[str, Any]:
        """Submit the weight for one round.

        The round is the next expected round unless supplied explicitly through
        a ``round`` form field or a ``?round=`` query parameter.  A weight is
        only accepted when every earlier round has been submitted and fewer
        than ``MAX_PENDING`` weights are waiting for judgment; otherwise the
        upload is rejected with 429 and nothing is stored.
        """
        # Cheap admission check before buffering the body: a large upload that
        # is certain to be rejected should not be received at all.
        await run_in_threadpool(store.check_admission, round_query)

        form = None
        temp_path = store.weights_dir / f".upload-{uuid.uuid4().hex}"
        try:
            if not request.headers.get("content-type", "").startswith(
                "multipart/form-data"
            ):
                raise EarlyStopError(
                    422,
                    "file_required",
                    "upload the weight as multipart/form-data with a file field",
                )
            form = await request.form()
            upload = _pick_upload(form)
            if upload is None:
                raise EarlyStopError(
                    422,
                    "file_required",
                    "multipart form must contain a weight file",
                )

            round_number = _one_int(
                [round_query, _form_int(form, ("round", "round_number", "epoch"))]
            )
            await run_in_threadpool(
                _persist_upload, upload, temp_path, resolved.max_weight_bytes
            )
            return await run_in_threadpool(
                store.submit,
                round_number=round_number,
                temp_path=temp_path,
                original_filename=upload.filename,
                content_type=upload.content_type,
            )
        except BaseException:
            _unlink(temp_path)
            raise
        finally:
            if form is not None:
                await form.close()

    @app.get("/stop", tags=["trainer"])
    def stop_info() -> dict[str, Any]:
        """Stop state, the round that triggered it, and best weight info."""
        return store.stop_info()

    @app.get("/best", tags=["trainer"])
    def download_best(upto_round: int | None = None) -> StreamingResponse:
        """Download the best weight.

        Only the best weight is retained.  ``upto_round`` lets a trainer ask for
        the best weight as of a given round; it succeeds when the overall best
        is at or before that round and fails otherwise.
        """
        return _weight_response(store.best_weight(upto_round=upto_round))

    # -------------------------------------------------------------- validator

    @app.get("/weights", tags=["validator"])
    def list_pending_weights(include_reported: bool = True) -> dict[str, Any]:
        """List weights that are waiting for judgment.

        ``include_reported=false`` omits rounds whose loss has already been
        reported but that still wait for earlier rounds, which keeps several
        validators from duplicating work.
        """
        return store.list_pending(include_reported=include_reported)

    @app.get("/weights/{round_number}", tags=["validator"])
    def download_weight(round_number: int) -> StreamingResponse:
        """Download a weight that has not been judged yet."""
        return _weight_response(store.stored_weight(round_number))

    @app.post("/loss", tags=["validator"])
    async def report_loss(request: Request) -> dict[str, Any]:
        """Report a validation loss.

        Accepts a JSON object such as ``{"round": 3, "loss": 0.42}``, form
        fields, or ``?round=3&loss=0.42``.  Reports may arrive out of order and
        concurrently; the first report for a round wins and later reports are
        acknowledged with ``accepted=false`` without changing the round's loss.
        """
        payload = await _loss_payload(request)
        return await run_in_threadpool(store.report_loss, payload.round, payload.loss)

    return app


# ------------------------------------------------------------------- parsing


def _pick(source: Any, keys: tuple[str, ...]) -> tuple[bool, Any]:
    for key in keys:
        if key in source:
            return True, source[key]
    return False, None


async def _loss_payload(request: Request) -> LossReport:
    body_values: dict[str, Any] = {}
    content_type = request.headers.get("content-type", "")
    if "json" in content_type:
        try:
            raw = await request.json()
        except Exception as exc:
            raise EarlyStopError(
                422, "invalid_request", "request body is not valid JSON"
            ) from exc
        if not isinstance(raw, dict):
            raise EarlyStopError(422, "invalid_request", "JSON body must be an object")
        body_values = raw
    elif "form" in content_type:
        form = await request.form()
        body_values = {
            key: value
            for key, value in form.items()
            if not isinstance(value, UploadFile)
        }
        await form.close()

    values: dict[str, Any] = {}
    for key, aliases in (("round", ROUND_KEYS), ("loss", LOSS_KEYS)):
        found, value = _pick(body_values, aliases)
        if not found:
            found, value = _pick(request.query_params, aliases)
        if found:
            values[key] = value

    try:
        return LossReport.model_validate(values)
    except ValidationError as exc:
        raise EarlyStopError(
            422,
            "invalid_loss_report",
            "a report needs an integer round and a finite numeric loss",
            details=_safe_errors(exc),
        ) from exc


def _pick_upload(form: Any) -> UploadFile | None:
    fallback: UploadFile | None = None
    for name, value in form.multi_items():
        if not isinstance(value, UploadFile):
            continue
        if name in FILE_FIELDS:
            return value
        if fallback is None:
            fallback = value
    return fallback


def _form_int(form: Any, names: tuple[str, ...]) -> int | None:
    for name in names:
        value = form.get(name)
        if value is not None and not isinstance(value, UploadFile):
            return _to_int(value)
    return None


def _to_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise EarlyStopError(
            422, "invalid_round", f"round must be an integer, got {value!r}"
        ) from exc


def _one_int(values: list[int | None]) -> int | None:
    present = [value for value in values if value is not None]
    if len(set(present)) > 1:
        raise EarlyStopError(
            422,
            "conflicting_round",
            "round was supplied more than once with different values",
        )
    return present[0] if present else None


def _safe_errors(exc: Exception) -> list[dict[str, Any]]:
    errors = getattr(exc, "errors", lambda **_: [])()
    return [
        {
            "type": error.get("type"),
            "loc": list(error.get("loc", ())),
            "msg": error.get("msg"),
        }
        for error in errors
    ]


# ---------------------------------------------------------------------- files


def _persist_upload(
    upload: UploadFile, dest: Path, limit: int | None
) -> None:
    """Copy the spooled upload to ``dest``, enforcing an optional size limit."""
    size = getattr(upload, "size", None)
    if limit is not None and size is not None and size > limit:
        raise EarlyStopError(
            413,
            "weight_too_large",
            f"weight exceeds the {limit} byte limit",
            limit=limit,
        )

    upload.file.seek(0)
    written = 0
    with open(dest, "xb") as out:
        while True:
            chunk = upload.file.read(CHUNK_SIZE)
            if not chunk:
                break
            written += len(chunk)
            if limit is not None and written > limit:
                raise EarlyStopError(
                    413,
                    "weight_too_large",
                    f"weight exceeds the {limit} byte limit",
                    limit=limit,
                )
            out.write(chunk)
        out.flush()
        os.fsync(out.fileno())


def _weight_response(weight: OpenedWeight) -> StreamingResponse:
    """Stream an already-open weight file and close it afterwards.

    The file handle was opened under the store lock, so a judgment that arrives
    mid-download and deletes the file cannot truncate this response.
    """
    headers = {
        "Content-Length": str(weight.size),
        "Content-Disposition": _content_disposition(weight.filename),
        "X-Round": str(weight.round),
    }
    meta = weight.meta or {}
    if "best_round" in meta:
        headers["X-Best-Round"] = str(meta["best_round"])
        headers["X-Best-Loss"] = repr(meta["best_loss"])
        if meta.get("stop_round") is not None:
            headers["X-Stop-Round"] = str(meta["stop_round"])
    return StreamingResponse(
        _iter_file(weight.file),
        media_type="application/octet-stream",
        headers=headers,
        background=BackgroundTask(_close_quietly, weight.file),
    )


def _iter_file(handle: BinaryIO) -> Iterator[bytes]:
    while True:
        chunk = handle.read(CHUNK_SIZE)
        if not chunk:
            return
        yield chunk


def _content_disposition(filename: str) -> str:
    quoted = quote(filename)
    if quoted != filename:
        return f"attachment; filename*=utf-8''{quoted}"
    return f'attachment; filename="{filename}"'


def _close_quietly(handle: BinaryIO) -> None:
    try:
        handle.close()
    except OSError:
        pass


def _unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
