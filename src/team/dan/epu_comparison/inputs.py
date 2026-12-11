"""Shared input and code checks for the EPU replacement experiment."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_fingerprint(repo: Path) -> str:
    """Accept ZIP submissions while detecting code/config changes after preparation."""
    files = sorted((repo / "src").rglob("*.py"))
    files += sorted(
        p for p in (repo / "config").rglob("*") if p.suffix in {".yaml", ".yml", ".json"}
    )
    if not files:
        raise ValueError("Repository source/configuration is missing")
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{path.relative_to(repo).as_posix()}\t{sha256(path)}\n".encode())
    return digest.hexdigest()


def load_bbd(path: Path) -> pd.DataFrame:
    """Read the original .xls layout; do not substitute it for the Cho–Kim loader."""
    frame = pd.read_excel(path, sheet_name="SK EPU Index Entire Period", engine="xlrd").iloc[:, :2]
    frame.columns = ["month", "epu_raw"]
    frame["month"] = pd.to_datetime(frame.month, format="%m/%Y").dt.to_period("M").astype(str)
    frame["epu_raw"] = pd.to_numeric(frame.epu_raw, errors="raise")
    if frame.empty or frame.month.duplicated().any() or not np.isfinite(frame.epu_raw).all():
        raise ValueError("BBD index contains missing/non-finite values or duplicate months")
    expected = pd.period_range(frame.month.min(), frame.month.max(), freq="M").astype(str)
    if list(frame.month.sort_values()) != list(expected):
        raise ValueError("BBD index has missing months")
    return frame
