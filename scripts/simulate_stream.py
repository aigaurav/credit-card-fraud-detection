"""Replay demo transactions against the running API as a live stream.

    python main.py serve                      # terminal 1
    python scripts/simulate_stream.py --n 300 # terminal 2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--csv", default=str(ROOT / "data" / "sample" / "demo_transactions.csv"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--delay", type=float, default=0.0, help="Seconds between transactions")
    args = ap.parse_args()

    df = pd.read_csv(args.csv).head(args.n)
    labels = df.pop("Class") if "Class" in df.columns else None
    tp = fp = fn = 0
    latencies = []
    for i, row in df.iterrows():
        t0 = time.perf_counter()
        r = requests.post(f"{args.api}/predict", json=row.to_dict(), timeout=10)
        latencies.append(1000 * (time.perf_counter() - t0))
        r.raise_for_status()
        res = r.json()
        actual = int(labels[i]) if labels is not None else None
        if res["is_fraud"]:
            tag = "FRAUD " if actual == 1 else "false alarm" if actual == 0 else ""
            print(f"[{i:5d}] ALERT  p={res['fraud_probability']:.4f}  amount={row['Amount']:9.2f}  {tag}")
        if actual is not None:
            tp += res["is_fraud"] and actual == 1
            fp += res["is_fraud"] and actual == 0
            fn += (not res["is_fraud"]) and actual == 1
        if args.delay:
            time.sleep(args.delay)

    lat = pd.Series(latencies)
    print(f"\nScored {len(df)} transactions | p50 {lat.median():.1f} ms | p95 {lat.quantile(0.95):.1f} ms")
    if labels is not None:
        print(f"Frauds caught {tp}/{tp + fn} | false alarms {fp}")
    print(requests.get(f"{args.api}/stats", timeout=5).json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
