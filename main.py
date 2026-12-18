"""Command line entry point.

    python main.py download                 # fetch + verify the dataset
    python main.py train                    # all models, 5-fold out-of-fold selection
    python main.py train --models logreg hist_gb
    python main.py predict data/sample/demo_transactions.csv -o scored.csv
    python main.py serve                    # FastAPI on :8000
"""
from __future__ import annotations

import argparse
import logging
import sys

from fraud_detection.config import load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Credit card fraud detection")
    ap.add_argument("--config", default=None, help="Path to config YAML")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="Download and verify the dataset")
    d.add_argument("--force", action="store_true")

    t = sub.add_parser("train", help="Train, evaluate and save the best model")
    t.add_argument("--models", nargs="+", help="Subset: logreg_baseline logreg random_forest svm hist_gb")

    p = sub.add_parser("predict", help="Score a CSV of transactions")
    p.add_argument("csv")
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--threshold", type=float, default=None)

    s = sub.add_parser("serve", help="Run the REST API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)

    if args.cmd == "download":
        from fraud_detection.data import download, load, validate

        download(cfg, force=args.force)
        df = load(cfg)
        validate(df, strict=True)
        print(f"OK: {len(df):,} transactions, {int(df['Class'].sum())} frauds ({df['Class'].mean():.3%})")

    elif args.cmd == "train":
        from fraud_detection.train import train_all

        out = train_all(cfg, models=args.models)
        b = out["results"][out["best"]]
        t, h = b["test"], b["test_high_risk"]
        print(f"\nSelected: {b['label']}  (test PR-AUC {t['pr_auc']:.4f}, ROC-AUC {t['roc_auc']:.4f})")
        print(f"  alert     thr {t['threshold']:.5f}: recall {t['recall']:.3f}  precision {t['precision']:.3f}")
        print(f"  high risk thr {h['threshold']:.4f}: recall {h['recall']:.3f}  precision {h['precision']:.3f}")
        print("Report: reports/model_comparison.md")

    elif args.cmd == "predict":
        import pandas as pd

        from fraud_detection.predict import FraudModel

        model = FraudModel(threshold=args.threshold)
        df = pd.read_csv(args.csv)
        res = pd.DataFrame(model.predict(df.to_dict("records")))
        out = pd.concat([df.reset_index(drop=True), res], axis=1)
        if args.output:
            out.to_csv(args.output, index=False)
            print(f"Wrote {len(out):,} rows to {args.output}")
        n = int(res["is_fraud"].sum())
        print(f"Flagged {n:,} of {len(res):,} transactions (threshold {model.threshold:.4f})")
        if "Class" in df.columns:
            caught = int((res["is_fraud"] & (df["Class"] == 1)).sum())
            print(f"Known frauds caught: {caught} / {int(df['Class'].sum())}")

    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("fraud_detection.api:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
