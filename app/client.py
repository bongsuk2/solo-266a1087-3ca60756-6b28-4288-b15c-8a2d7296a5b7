"""A trainer/validator client for the early-stopping API.

Run it against a live service to drive one round at a time or to inspect
state::

    python -m app.client status
    python -m app.client submit --round 1 weights/epoch1.bin
    python -m app.client patch --round 2 --base-round 1 weights/epoch2.bin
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
from urllib.parse import urlencode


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


def _diff_segments(
    base: bytes, weight: bytes
) -> tuple[list[tuple[int, int]], bytes]:
    """Return disjoint ``(offset, length)`` regions and their replacement bytes.

    Adjacent changed runs are coalesced, so the region offsets stay strictly
    increasing and the regions never overlap.  A size mismatch is the caller's
    problem: the service only accepts patches whose base and result are the
    same length.
    """
    if len(base) != len(weight):
        raise ValueError(
            f"base and weight differ in size: {len(base)} != {len(weight)}"
        )
    segments: list[tuple[int, int]] = []
    payload = bytearray()
    offset = 0
    total = len(base)
    while offset < total:
        if base[offset] == weight[offset]:
            offset += 1
            continue
        start = offset
        while offset < total and base[offset] != weight[offset]:
            payload.append(weight[offset])
            offset += 1
        segments.append((start, offset - start))
    return segments, bytes(payload)


def _patch_part_body(
    segments: list[tuple[int, int]], payload: bytes
) -> tuple[bytes, str]:
    boundary = "p4tchb0undaryf1eld"
    head = (
        b"--" + boundary.encode() + b"\r\n"
        b'Content-Disposition: form-data; name="segments"\r\n\r\n'
        + json.dumps(
            [{"offset": off, "length": length} for off, length in segments]
        ).encode()
        + b"\r\n"
    )
    file_head = (
        b"--" + boundary.encode() + b"\r\n"
        b'Content-Disposition: form-data; name="file"; filename="part.bin"\r\n'
        b"Content-Type: application/octet-stream\r\n\r\n"
    )
    body = head + file_head + payload + b"\r\n--" + boundary.encode() + b"--\r\n"
    return body, f"multipart/form-data; boundary={boundary}"


def _run_patch(base_url: str, args: argparse.Namespace, *, as_json: bool) -> int:
    """Drive the full differential flow for one new weight."""
    base = base_url
    weight_bytes = args.weight.read_bytes()

    # 1. Open the session; the service selects and snapshots the base weight.
    body = json.dumps(
        {"round": args.round, "base_round": args.base_round}
    ).encode()
    status, payload, _ = _request(base, "POST", "/patches", body, "application/json")
    if not 200 <= status < 300:
        return _print(status, payload, True)
    session = json.loads(payload)
    session_id = session["session_id"]
    base_size = int(session["base_size"])
    if len(weight_bytes) != base_size:
        message = (
            f"weight is {len(weight_bytes)} bytes but the base round "
            f"{args.base_round} is {base_size} bytes; patches preserve size"
        )
        _request(base, "DELETE", f"/patches/{session_id}")
        print(message, file=sys.stderr)
        return 1

    # 2. Download the base the service selected and compute the byte ranges.
    status, base_payload, _ = _request(
        base, "GET", f"/weights/{args.base_round}"
    )
    if not 200 <= status < 300:
        _request(base, "DELETE", f"/patches/{session_id}")
        return _print(status, base_payload, True)
    segments, replacement = _diff_segments(base_payload, weight_bytes)
    if not segments:
        print("weight is identical to the base; nothing to upload", file=sys.stderr)
        _request(base, "DELETE", f"/patches/{session_id}")
        return 1

    # 3. Send the regions in bounded parts, each request staying under the
    #    one-full-weight temporary-file limit enforced server-side.
    cursor = 0
    payload_cursor = 0
    part_count = 0
    while cursor < len(segments):
        chunk: list[tuple[int, int]] = []
        chunk_bytes = 0
        while cursor < len(segments):
            offset, length = segments[cursor]
            if chunk and chunk_bytes + length > args.max_part_bytes:
                break
            chunk.append((offset, length))
            chunk_bytes += length
            cursor += 1
        body, content_type = _patch_part_body(
            chunk, replacement[payload_cursor : payload_cursor + chunk_bytes]
        )
        payload_cursor += chunk_bytes
        status, part_payload, _ = _request(
            base,
            "POST",
            f"/patches/{session_id}/parts",
            body,
            content_type,
        )
        if not 200 <= status < 300:
            _request(base, "DELETE", f"/patches/{session_id}")
            return _print(status, part_payload, True)
        part_count += 1

    # 4. Rebuild and register the new round.
    query = urlencode({"filename": args.weight.name})
    status, committed, _ = _request(
        base, "POST", f"/patches/{session_id}/commit?{query}"
    )
    if as_json:
        sys.stdout.write(committed.decode(errors="replace"))
        sys.stdout.write("\n")
    else:
        print(
            f"committed round {args.round} from base {args.base_round} "
            f"in {part_count} part(s), {len(replacement)} replaced bytes"
        )
        if not 200 <= status < 300:
            sys.stdout.write(committed.decode(errors="replace"))
            sys.stdout.write("\n")
    return 0 if 200 <= status < 300 else 1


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

    patch = sub.add_parser(
        "patch",
        help="submit a weight as byte-range patches against a retained base",
    )
    patch.add_argument("weight", type=Path)
    patch.add_argument("--round", type=int, required=True)
    patch.add_argument(
        "--base-round",
        type=int,
        required=True,
        help="Still-downloadable round whose weight is used as the base.",
    )
    patch.add_argument(
        "--max-part-bytes",
        type=int,
        default=1024 * 1024,
        help="Maximum replacement bytes carried by one parts request.",
    )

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

    if args.command == "patch":
        return _run_patch(base, args, as_json=args.json)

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
