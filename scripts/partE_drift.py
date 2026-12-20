"""Part E drift detection: KS + PSI for six numeric inputs and weather, test set and shifted test set vs the training reference.
Run:  PYTHONPATH=. python scripts/partE_drift.py        Writes the 'drift' section of reports/partE_serving_and_responsible_ai.md
"""
import pandas as pd

from mlops.drift import drift_table, make_shifted, weather_counts
from src.report_utils import md_table, update_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
TITLE = "# Part E - Serving, MLOps and responsible AI"
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
shifted, n_heavy, n_relabel, n_target = make_shifted(test)
a, b = drift_table(train, test), drift_table(train, shifted)
print("(a) train vs test\n", a.round(4).to_string(index=False))
print("(b) train vs shifted test\n", b.round(4).to_string(index=False))
ref_missing = int(train.weather.isna().sum())
print(f"missing weather: {ref_missing} of {len(train)} reference rows, {int(test.weather.isna().sum())} of {len(test)} test rows")
print(f"shifted set: heavy_rain {n_heavy} -> {n_target} of {len(test)} rows ({n_relabel} relabelled)")
psi_a = a.set_index("feature")["PSI"]
psi_b = b.set_index("feature")["PSI"]
dist_b = psi_b[[i for i in psi_b.index if i.startswith("distance_km")][0]]
check1 = bool(dist_b > 0.2)
check2 = bool((psi_a <= 0.2).all())
print(f"CHECK shifted distance_km PSI {dist_b:.3f} > 0.2: {check1}; CHECK no unshifted PSI above 0.2: {check2}")


def fmt(df):
    return md_table(df.assign(**{"KS p-value": df["KS p-value"].map(lambda v: "" if pd.isna(v) else f"{v:.3g}"),
                                 "KS statistic": df["KS statistic"].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")}))


txt = ("Reference: `data/train.csv` (" + f"{len(train)} rows; {ref_missing} with missing weather). Numeric inputs: two-sample "
       "Kolmogorov-Smirnov test and PSI with 10 bins whose edges are the reference quantiles (duplicate edges dropped, "
       "1e-4 added to empty bins; `bins used` is the actual count - `promo_used` collapses to one bin, whose PSI is 0 by "
       "definition). `prep_time_min` is monitored as a data input but is not a model feature (excluded in the Stage 1 "
       "leakage register). Weather PSI uses four categories: clear, rain, heavy_rain and missing. Flags: PSI < 0.1 no drift, "
       "0.1-0.2 monitor, > 0.2 significant drift.\n\n### (a) Training reference vs test set\n\n" + fmt(a) +
       f"\n\n### (b) Training reference vs shifted test set\n\nShift: `distance_km` + 4 and rows of every other weather value "
       f"(including the {int(test.weather.isna().sum())} missing-weather rows) relabelled `heavy_rain` (random choice, seed 42) "
       f"until heavy_rain is exactly 25% of the rows: {n_heavy} -> {n_target} of {len(test)} ({n_relabel} relabelled).\n\n"
       + fmt(b) + f"\n\nChecks: shifted `distance_km` PSI = {dist_b:.3f} ({'above' if check1 else 'NOT above'} 0.2); "
       f"unshifted comparison has {'no PSI above 0.2' if check2 else 'a PSI above 0.2'}.\n\n"
       "**Retraining rule (rewrite in your own words):** retrain the models when any model input reaches PSI above 0.2 for two "
       "consecutive weekly checks, or when the weather PSI does, and re-run the release gates on the new candidate before "
       "promoting it. A PSI between 0.1 and 0.2 only raises a monitoring alert; also retrain on a calendar schedule "
       "(for example quarterly) even without drift, because drift in the target is invisible to input-only checks.")
update_section(REPORT, "drift", "## 4. Drift detection\n\n" + txt, TITLE)
print("updated section 'drift'")
