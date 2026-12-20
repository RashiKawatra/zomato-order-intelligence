"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI).

Reference = data/train.csv; compared with (a) data/test.csv and (b) a shifted copy of the test set.
PSI = sum over bins of (actual share - expected share) * ln(actual share / expected share); bins are the reference
deciles (duplicate edges dropped); empty bins get 1e-4. Flags: PSI < 0.1 no drift, 0.1-0.2 monitor, > 0.2 significant.
"""
import numpy as np
import pandas as pd
from scipy import stats

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURE = {"prep_time_min"}                  # excluded in the Stage 1 leakage register (not known at order time)
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def _shares(counts):
    s = np.asarray(counts, dtype=float) / np.sum(counts)
    s[s == 0] = EPS
    return s


def psi_from_shares(expected, actual):
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_numeric(ref, cur, bins=10):
    ref, cur = pd.Series(ref).dropna().to_numpy(float), pd.Series(cur).dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))       # duplicate edges dropped
    inner = edges[1:-1]
    n_bins = len(inner) + 1
    if n_bins == 1:
        return 0.0, 1                                                      # a single bin: PSI is 0 by definition
    cuts = np.concatenate([[-np.inf], inner, [np.inf]])
    e = _shares(np.histogram(ref, bins=cuts)[0])
    a = _shares(np.histogram(cur, bins=cuts)[0])
    return psi_from_shares(e, a), n_bins


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def weather_counts(s):
    s = s.fillna("missing")
    return [int((s == c).sum()) for c in WEATHER_CATS]


def drift_table(ref, cur):
    rows = []
    for c in NUMERIC:
        ks = stats.ks_2samp(ref[c].dropna(), cur[c].dropna())
        psi, nb = psi_numeric(ref[c], cur[c])
        rows.append({"feature": c + (" (not a model feature)" if c in NOT_MODEL_FEATURE else ""), "KS statistic": ks.statistic,
                     "KS p-value": ks.pvalue, "PSI": psi, "bins used": nb, "flag": flag(psi)})
    e, a = _shares(weather_counts(ref["weather"])), _shares(weather_counts(cur["weather"]))
    psi = psi_from_shares(e, a)
    rows.append({"feature": "weather (clear, rain, heavy_rain, missing)", "KS statistic": np.nan, "KS p-value": np.nan,
                 "PSI": psi, "bins used": len(WEATHER_CATS), "flag": flag(psi)})
    return pd.DataFrame(rows)


def make_shifted(test, seed=42):
    """distance_km + 4; other weather values (including missing) relabelled heavy_rain until heavy_rain is exactly 25%."""
    out = test.copy()
    out["distance_km"] = out["distance_km"] + 4
    target = int(round(0.25 * len(out)))
    cur = int((out["weather"] == "heavy_rain").sum())
    cand = out.index[out["weather"] != "heavy_rain"].to_numpy()          # NaN != 'heavy_rain' is True, so missing rows are candidates
    pick = np.random.default_rng(seed).choice(cand, size=target - cur, replace=False)
    out.loc[pick, "weather"] = "heavy_rain"
    assert int((out["weather"] == "heavy_rain").sum()) == target
    return out, cur, target - cur, target
