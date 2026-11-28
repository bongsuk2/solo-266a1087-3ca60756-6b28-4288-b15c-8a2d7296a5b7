# Training early stopping service

A FastAPI service that runs early stopping for **one** training job.

A trainer submits one weight file per round, in round order. Validators
download weights and report validation losses whenever they finish, so reports
can arrive concurrently and out of order. The service judges rounds as a
contiguous prefix, keeps only the best weight, and stops training once the best
loss has not improved for `PATIENCE` judged rounds.

State lives in SQLite plus the weight files on disk, so a restart picks up
exactly where it left off: pending weights are still downloadable, reported-but-
unjudged losses are judged, and the best weight stays downloadable after a stop.

## Run it

```bash
docker compose up --build
```

That starts the API on `http://localhost:8000` with a named volume for state.
Tune behaviour with environment variables:

```bash
PATIENCE=5 MAX_PENDING=8 docker compose up --build
```

Without Docker:

```bash
pip install -r requirements.txt
DATA_DIR=./data uvicorn app.main:create_app --factory --port 8000
```

| Variable           | Default | Meaning                                                 |
| ------------------ | ------- | ------------------------------------------------------- |
| `DATA_DIR`         | `./data`| Where SQLite and weight files live                       |
| `PATIENCE`         | `3`     | Judged rounds without a new best before stopping         |
| `MAX_PENDING`      | `4`     | Max weights awaiting judgment before uploads are refused |
| `MAX_WEIGHT_BYTES` | `0`     | Per-file upload limit in bytes; `0` means unlimited      |

Interactive docs are at `/docs`.

## Concepts

* **Round** – one training step that submits one weight file. Rounds are
  numbered `1, 2, 3, …` and must be submitted in that order.
* **Pending** – submitted but not yet judged.
* **Judged** – the round has a loss report and every earlier round is judged.
  Rounds are judged strictly in order, so a late report for round 2 holds up
  rounds 3 and later even if their losses are already in.
* **First report wins** – a second report for the same round is acknowledged
  with `accepted: false` and does not change anything.
* **Best** – a round becomes the best only when its loss is *strictly lower*
  than the previous best. The first judged round is always the initial best.
* **Stop** – when `PATIENCE` rounds in a row are judged without a new best, the
  job stops at that round (the earliest round that triggered the stop).
  Rounds after it are deleted, new weights are refused, and only the best
  weight is kept.

## API

### Trainer

**`GET /status`** – can training continue?

```json
{
  "state": "running",
  "can_continue": true,
  "can_submit": true,
  "needs_slot": false,
  "stopped": false,
  "next_round": 2,
  "submitted_through": 1,
  "pending_count": 1,
  "max_pending": 4,
  "patience": 3,
  "last_decided_round": 0,
  "best_round": null,
  "best_loss": null,
  "best": null,
  "stop_round": null,
  "earliest_stop_round": null
}
```

`state` is one of:

| `state`           | Trainer should…                                     |
| ----------------- | --------------------------------------------------- |
| `running`         | submit `next_round`                                 |
| `waiting_for_slot`| wait for validators to free a pending slot          |
| `stopped`         | stop and download the best weight                   |

**`POST /weights`** – multipart upload with a `file` field. The round defaults
to the next expected one; override it with a `round` form field or `?round=N`.
Returns `201` with the same body as `/status` plus `accepted` and `round`.

Errors: `409 round_already_submitted`, `409 out_of_order`,
`429 pending_limit_reached`, `409 stopped`, `413 weight_too_large`.

**`GET /stop`** – stop state and the round that triggered it:

```json
{
  "stopped": true,
  "stop_round": 3,
  "earliest_stop_round": 3,
  "trigger_round": 3,
  "best": {"round": 1, "loss": 0.5, "download_url": "/best"},
  "best_weight_available": true,
  "last_decided_round": 3,
  "max_pending": 4,
  "patience": 3
}
```

**`GET /best`** – download the best weight (`application/octet-stream`, with
`X-Round`, `X-Best-Round`, `X-Best-Loss`, `X-Stop-Round` headers). Pass
`?upto_round=N` to assert you want the best as of round `N`; this fails with
`404` when the overall best is newer than `N`, so a trainer that stopped at
round `N` can verify it got the right artifact.

### Validator

**`GET /weights`** – weights still awaiting judgment. `?include_reported=false`
hides rounds that already have a loss (they are only waiting on earlier
rounds), which avoids duplicate work across validators.

**`GET /weights/{round}`** – download a pending weight.

**`POST /loss`** – report a loss as JSON (`{"round": 3, "loss": 0.42}`), as
form fields, or as query parameters. The response is the new `/status`
snapshot plus `accepted`, `round` and `loss`; a duplicate report also includes
`duplicate_reason`.

## Typical loop

```text
trainer:   GET  /status               -> running, next_round=1
trainer:   POST /weights              -> 201 accepted (round 1)
validator: GET  /weights?include_reported=false
validator: GET  /weights/1
validator: POST /loss {"round":1,"loss":0.93}
trainer:   GET  /status               -> running, best_round=1
...
trainer:   GET  /status               -> stopped, earliest_stop_round=7
trainer:   GET  /best?upto_round=7    -> best weight
```

There is a small CLI for this loop:

```bash
python -m app.client status
python -m app.client pending --fresh
python -m app.client submit --round 1 epoch-1.pt
python -m app.client report --round 1 --loss 0.93
python -m app.client stop
python -m app.client best --output best.pt
```

Set `--base-url` or `EARLY_STOP_URL` to point it elsewhere.

## Notes on durability

* Every state change is a single SQLite transaction, so judging a report and
  stopping the job cannot be split by a crash.
* On startup the database is the source of truth: rounds after the stop point
  and weights that lost to the best are removed, along with any weight file the
  database does not reference and any leftover temporary upload.
* Downloads open the file under the store lock and then stream from the open
  handle, so a judgment that discards a file mid-download cannot truncate the
  response.
* One instance is assumed to serve one job. SQLite runs in WAL mode with a
  process-wide lock; that is enough for a single container. Running several
  replicas against one `DATA_DIR` is not supported.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```
