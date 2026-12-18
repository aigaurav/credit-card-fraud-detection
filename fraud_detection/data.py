"""Download, validate, load and split the credit card transactions dataset."""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from .config import resolve

log = logging.getLogger(__name__)

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = ["Time", *PCA_COLUMNS, "Amount"]
TARGET = "Class"
EXPECTED_ROWS = 284_807
EXPECTED_FRAUDS = 492


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(cfg: dict, force: bool = False) -> Path:
    """Stream the CSV to data/raw, verify its MD5, and return the path."""
    dest = resolve(cfg["data"]["raw_path"])
    expected = cfg["data"].get("md5")
    if dest.exists() and not force:
        if not expected or md5sum(dest) == expected:
            log.info("Dataset already present at %s", dest)
            return dest
        log.warning("Checksum mismatch for %s, downloading again", dest)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    url = cfg["data"]["url"]
    log.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as fh:
            for block in r.iter_content(chunk_size=1 << 20):
                fh.write(block)
                done += len(block)
                if total:
                    print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    if expected and (got := md5sum(tmp)) != expected:
        tmp.unlink()
        raise RuntimeError(f"MD5 mismatch: expected {expected}, got {got}")
    tmp.rename(dest)
    log.info("Saved %s", dest)
    return dest


def validate(df: pd.DataFrame, strict: bool = False) -> None:
    """Schema and sanity checks. strict=True also checks the exact Kaggle row/fraud counts."""
    missing = [c for c in [*FEATURE_COLUMNS, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Dataset contains missing values")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be binary 0/1")
    if (df["Amount"] < 0).any():
        raise ValueError("Negative transaction amounts")
    if strict:
        if len(df) != EXPECTED_ROWS or int(df[TARGET].sum()) != EXPECTED_FRAUDS:
            raise ValueError(
                f"Expected {EXPECTED_ROWS} rows / {EXPECTED_FRAUDS} frauds, "
                f"got {len(df)} / {int(df[TARGET].sum())}"
            )


def load(cfg: dict) -> pd.DataFrame:
    path = resolve(cfg["data"]["raw_path"])
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python main.py download")
    df = pd.read_csv(path, dtype={c: np.float32 for c in FEATURE_COLUMNS} | {TARGET: np.int8})
    validate(df)
    return df


@dataclass
class Splits:
    """dev = 80% used for cross-validation, model selection, thresholds and the final fit.
    test = 20% held out and scored once for the final report."""

    X_dev: pd.DataFrame
    y_dev: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series

    def summary(self) -> dict:
        out = {}
        for name in ("dev", "test"):
            y = getattr(self, f"y_{name}")
            out[name] = {"rows": int(len(y)), "frauds": int(y.sum()), "fraud_rate": round(float(y.mean()), 6)}
        return out


def split(df: pd.DataFrame, cfg: dict) -> Splits:
    """Stratified development / test split (fraud rate is the same in both)."""
    X, y = df[FEATURE_COLUMNS], df[TARGET]
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=cfg["data"]["test_size"], stratify=y, random_state=cfg["seed"]
    )
    return Splits(X_dev, y_dev, X_test, y_test)
