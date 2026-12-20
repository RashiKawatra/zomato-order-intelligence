"""Release gates: data quality, model quality and output sanity. Exits non-zero if any gate fails.

Run:  PYTHONPATH=. python mlops/pipeline_gates.py                (passing run on the real data)
      PYTHONPATH=. python mlops/pipeline_gates.py --demo-fail    (deliberately failing run: distance_km made constant)
Options: --train PATH (training csv), --min-minority-share 0.05 (configurable: a naturally rare event can sit below 5%).
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.features import make_preprocessor, training_freq_counts, build_features
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

TARGET, ETA = "cancelled", "delivery_time_min"


def _rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def data_quality_gate(train, expected_features, min_minority):
    reasons, ok = [], True
    freq = training_freq_counts(train)
    pipe = Pipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq})),
                     ("prep", make_preprocessor(False))])
    X = pipe.fit_transform(train.drop(columns=[TARGET]))
    X = np.asarray(X, dtype=float)
    checks = [
        (not np.isnan(X).any(), "no missing values after the pipeline's imputation", f"{int(np.isnan(X).sum())} missing cells remain"),
        (X.shape[1] == expected_features, f"feature count equals the expected {expected_features}",
         f"feature count {X.shape[1]} != expected {expected_features}"),
        (set(train[TARGET].dropna().unique()) == {0, 1}, "cancelled is a binary 0/1 target", f"target values {sorted(train[TARGET].dropna().unique())}"),
    ]
    const = [i for i in range(X.shape[1]) if np.nanstd(X[:, i]) == 0]
    checks.append((not const, "no constant feature", f"{len(const)} constant feature column(s) after preprocessing (index {const[:5]})"))
    share = float(train[TARGET].mean())
    share = min(share, 1 - share)
    checks.append((share >= min_minority, f"minority-class share {share:.3f} >= {min_minority}", f"minority-class share {share:.3f} < {min_minority}"))
    for good, ok_msg, bad_msg in checks:
        ok &= bool(good)
        reasons.append(("PASS: " + ok_msg) if good else ("FAIL: " + bad_msg))
    return ok, reasons


def model_gate(train, test):
    reasons, ok = [], True
    eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
    base = _rmse(test[ETA], np.full(len(test), train[ETA].mean()))
    rm = _rmse(test[ETA], eta.predict(test))
    red = 1 - rm / base
    good = red >= 0.30
    ok &= good
    reasons.append(f"{'PASS' if good else 'FAIL'}: ETA test RMSE {rm:.4f} is {red * 100:.1f}% below baseline {base:.4f} (need >= 30%)")
    p = cancel.predict_proba(test)[:, 1]
    pr, rate = float(average_precision_score(test[TARGET], p)), float(test[TARGET].mean())
    good = pr >= 2 * rate
    ok &= good
    reasons.append(f"{'PASS' if good else 'FAIL'}: cancel-risk PR-AUC {pr:.4f} vs 2 x positive rate {2 * rate:.4f}")
    good = not np.isnan(p).any()
    ok &= good
    reasons.append(f"{'PASS' if good else 'FAIL'}: predicted probabilities contain no NaN")
    return ok, reasons


def output_gate(test):
    reasons, ok = [], True
    eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
    thr = float(json.load(open("models/cancel_threshold.json"))["threshold"])
    labels = (cancel.predict_proba(test)[:, 1] >= thr).astype(int)
    good = set(np.unique(labels)) <= {0, 1}
    ok &= good
    reasons.append(f"{'PASS' if good else 'FAIL'}: cancel-risk labels are only 0 or 1 (values {sorted(set(labels.tolist()))})")
    e = eta.predict(test)
    good = bool((e > 0).all())
    ok &= good
    reasons.append(f"{'PASS' if good else 'FAIL'}: all ETA predictions are positive (min {e.min():.2f} min)")
    return ok, reasons


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority-share", type=float, default=0.05)
    ap.add_argument("--demo-fail", action="store_true", help="make distance_km constant in a copy of the training data")
    a = ap.parse_args(argv)
    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    if a.demo_fail:
        train = train.copy()
        train["distance_km"] = 3.0
        print("[demo] distance_km set to a constant in a copy of the training data")
    expected = int(joblib.load("models/cancel_pipeline.joblib")[:-1].transform(test.head(5)).shape[1])
    all_ok = True
    for name, fn in [("GATE 1 data quality", lambda: data_quality_gate(train, expected, a.min_minority_share)),
                     ("GATE 2 model", lambda: model_gate(train, test)), ("GATE 3 output", lambda: output_gate(test))]:
        ok, reasons = fn()
        print(f"{name}: {'PASSED' if ok else 'FAILED'}")
        for r in reasons:
            print("   ", r)
        all_ok &= ok
    print("RELEASE GATES:", "ALL PASSED" if all_ok else "BLOCKED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
