"""A trainer/validator client for the early-stopping API.

Run it against a live service to drive one round at a time or to inspect
state::

    python -m app.client status
    python -m app.client submit --round 1 weights/epoch1.bin
    python -m app.client report --round 1 --loss 0.93
    python -m app.client best --output best.bin
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


def _request(
    base_url: str,
    method: str,
    path: str,
    body: bytes | None = None,
    content_type: str | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    request = urllib.request.Request(
        base_url.rstrip("/") + path, data=body, method=method
    )
    if content_type:
        request.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers)


def _print(status: int, payload: bytes, as_json: bool) -> int:
    if as_json:
        sys.stdout.write(payload.decode(errors="replace"))
        sys.stdout.write("\n")
    else:
        text = payload.decode(errors="replace")
        try:
            print(json.dumps(json.loads(text), indent=2))
        except json.JSONDecodeError:
            print(text)
    return 0 if 200 <= status < 300 else 1


def _multipart(
    fields: dict[str, str], filename: str, data: bytes
) -> tuple[bytes, str]:
    boundary = "b0a7c3d5e1f2a3b4"
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            b"--" + boundary.encode() + b"\r\n"
            b'Content-Disposition: form-data; name="' + name.encode() + b'"\r\n\r\n'
            + value.encode() + b"\r\n"
        )
    parts.append(
        b"--" + boundary.encode() + b"\r\n"
        b'Content-Disposition: form-data; name="file"; filename="'
        + filename.encode() + b'"\r\n'
        b"Content-Type: application/octet-stream\r\n\r\n" + data + b"\r\n"
    )
    parts.append(b"--" + boundary.encode() + b"--\r\n")
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=os.environ.get("EARLY_STOP_URL", "http://localhost:8000"),
    )
    parser.add_argument("--json", action="store_true", help="print raw JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="show whether training may continue")

    submit = sub.add_parser("submit", help="upload a weight for the next round")
    submit.add_argument("weight", type=Path)
    submit.add_argument("--round", type=int, default=None)

    report = sub.add_parser("report", help="report a validation loss")
    report.add_argument("--round", type=int, required=True)
    report.add_argument("--loss", type=float, required=True)

    sub.add_parser("stop", help="show the stop state")

    pending = sub.add_parser("pending", help="list weights awaiting judgment")
    pending.add_argument("--fresh", action="store_true", help="only unreported")

    best = sub.add_parser("best", help="download the best weight")
    best.add_argument("--output", type=Path, default=None)
    best.add_argument("--upto-round", type=int, default=None)

    args = parser.parse_args(argv)
    base = args.base_url

    if args.command == "status":
        status, body, _ = _request(base, "GET", "/status")
        return _print(status, body, args.json)

    if args.command == "stop":
        status, body, _ = _request(base, "GET", "/stop")
        return _print(status, body, args.json)

    if args.command == "pending":
        suffix = "?include_reported=false" if args.fresh else ""
        status, body, _ = _request(base, "GET", "/weights" + suffix)
        return _print(status, body, args.json)

    if args.command == "report":
        body = json.dumps({"round": args.round, "loss": args.loss}).encode()
        status, payload, _ = _request(
            base, "POST", "/loss", body, "application/json"
        )
        return _print(status, payload, args.json)

    if args.command == "submit":
        data = args.weight.read_bytes()
        fields = {} if args.round is None else {"round": str(args.round)}
        body, content_type = _multipart(fields, args.weight.name, data)
        status, payload, _ = _request(base, "POST", "/weights", body, content_type)
        return _print(status, payload, args.json)

    if args.command == "best":
        path = "/best"
        if args.upto_round is not None:
            path += f"?upto_round={args.upto_round}"
        status, payload, headers = _request(base, "GET", path)
        if not 200 <= status < 300:
            return _print(status, payload, True)
        output = args.output or Path(_filename_from(headers) or "best.bin")
        output.write_bytes(payload)
        print(f"wrote {len(payload)} bytes to {output}")
        return 0

    return 2


def _filename_from(headers: dict[str, str]) -> str | None:
    disposition = next(
        (value for key, value in headers.items() if key.lower() == "content-disposition"),
        None,
    )
    if not disposition or 'filename="' not in disposition:
        return None
    return disposition.split('filename="', 1)[1].split('"', 1)[0]


if __name__ == "__main__":
    raise SystemExit(main())
