"""Out-of-time drift check: compare day 1 of the dataset with day 2 using PSI,
and see how the served model holds up on each day.

    python scripts/drift_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import average_precision_score  # noqa: E402

from fraud_detection.config import load_config, resolve  # noqa: E402
from fraud_detection.data import FEATURE_COLUMNS, load  # noqa: E402
from fraud_detection.monitoring import drift_report  # noqa: E402
from fraud_detection.predict import FraudModel  # noqa: E402


def main() -> int:
    cfg = load_config()
    df = load(cfg)
    day1, day2 = df[df.Time < 86_400], df[df.Time >= 86_400]
    rep = drift_report(day1[FEATURE_COLUMNS].drop(columns="Time"), day2[FEATURE_COLUMNS].drop(columns="Time"))
    out = resolve("reports") / "drift_day1_vs_day2.csv"
    rep.to_csv(out, index=False)
    print("Top features by PSI (day 1 -> day 2):")
    print(rep.head(10).to_string(index=False))
    print(f"\nStatus counts: {rep.status.value_counts().to_dict()}  (full table: {out})")

    model = FraudModel()
    for name, part in (("day 1", day1), ("day 2", day2)):
        p = model.predict_proba(part[FEATURE_COLUMNS])
        flagged = p >= model.threshold
        recall = (flagged & (part.Class == 1)).sum() / part.Class.sum()
        print(f"{name}: {len(part):,} tx, {int(part.Class.sum())} frauds, "
              f"PR-AUC {average_precision_score(part.Class, p):.3f}, recall {recall:.3f} "
              f"(includes training rows; for a stability check only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
