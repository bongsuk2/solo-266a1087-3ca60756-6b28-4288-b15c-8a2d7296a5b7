"""Runtime configuration for the early-stopping service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _read_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:  # pragma: no cover - exercised via tests
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _read_size_limit(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = int(raw)
    except ValueError as exc:  # pragma: no cover - exercised via tests
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value or None


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    patience: int = 3
    max_pending: int = 4
    max_weight_bytes: int | None = None

    @classmethod
    def from_env(
        cls,
        *,
        data_dir: str | Path | None = None,
        patience: int | None = None,
        max_pending: int | None = None,
        max_weight_bytes: int | None = None,
    ) -> Settings:
        resolved_data_dir = Path(data_dir or os.environ.get("DATA_DIR", "./data"))
        resolved_patience = (
            patience if patience is not None else _read_positive_int("PATIENCE", 3)
        )
        resolved_max_pending = (
            max_pending
            if max_pending is not None
            else _read_positive_int("MAX_PENDING", 4)
        )
        resolved_max_weight_bytes = (
            max_weight_bytes
            if max_weight_bytes is not None
            else _read_size_limit("MAX_WEIGHT_BYTES")
        )
        if resolved_patience < 1:
            raise ValueError("patience must be >= 1")
        if resolved_max_pending < 1:
            raise ValueError("max_pending must be >= 1")
        if resolved_max_weight_bytes is not None and resolved_max_weight_bytes < 0:
            raise ValueError("max_weight_bytes must be >= 0")
        return cls(
            data_dir=resolved_data_dir,
            patience=resolved_patience,
            max_pending=resolved_max_pending,
            max_weight_bytes=resolved_max_weight_bytes,
        )
