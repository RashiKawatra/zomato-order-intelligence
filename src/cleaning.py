"""Part A: cleaning, outlier flagging and train-only imputation for orders.csv."""
import numpy as np
import pandas as pd

MISS_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")


def load_raw(path="data/orders.csv"):
    """keep_default_na=False keeps the text 'NA' until cleaning step 2;
    na_values=[''] still turns genuinely empty cells into missing values."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df):
    """Total missing cells across distance_km, prep_time_min, rider_load, weather."""
    return int(df[MISS_COLS].isna().sum().sum())


def _log(log, step, df):
    if log is not None:
        log.append({"step": step, "rows": len(df), "missing_cells": missing_cells(df)})


def parse_order_ts(s):
    """Parse each of the two formats with its own explicit format string."""
    s = s.astype(str).str.strip()
    year_first = s.str.match(r"^\d{4}-\d{2}-\d{2} ")
    a = pd.to_datetime(s.where(year_first), format="%Y-%m-%d %H:%M")
    b = pd.to_datetime(s.where(~year_first), format="%d/%m/%Y %H:%M")
    return a.fillna(b)


def clean_orders(df, log=None):
    """Cleaning steps 1-4, in order. If `log` (a list) is given, row count and
    missing-cell count are appended after the raw data and after every step."""
    _log(log, "raw", df)

    # step 1: exact duplicates, keep first
    out = df.drop_duplicates(keep="first").copy()
    _log(log, "1. remove exact duplicates", out)

    # step 2: standardise strings
    for col in ["city", "weather", "payment_mode"]:
        out[col] = out[col].str.strip()
    out["city"] = out["city"].str.title().replace({"Bangalore": "Bengaluru"})
    out["weather"] = out["weather"].replace("NA", np.nan)
    _log(log, "2. standardise strings (text NA -> missing)", out)

    # step 3: correct types
    v = (out["order_value_inr"].astype(str)
         .str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip())
    out["order_value_inr"] = pd.to_numeric(v).astype(float)
    out["order_ts"] = parse_order_ts(out["order_ts"])
    _log(log, "3. correct types (value -> float, ts -> datetime)", out)

    # step 4: impossible values (items == 0, negative distance). Missing values and
    # extreme baskets are deliberately left untouched.
    bad = (out["items"] == 0) | (out["distance_km"] < 0)
    out = out[~bad].reset_index(drop=True)
    _log(log, "4. remove impossible values", out)
    return out


def assert_clean(df):
    """Loud checks that must pass after cleaning."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {df['city'].unique()}"
    assert (df["items"] >= 1).all(), "items < 1 found"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance found"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01..2026-04-30"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"


def flag_outliers(train, test):
    """IQR fences learned on TRAIN only, applied to both. Rows are kept, only flagged."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test, {"q1": q1, "q3": q3, "iqr": iqr, "lower": lo, "upper": hi}


def impute_train_test(train, test):
    """Medians (numeric) and mode (weather) from TRAIN only, applied to both."""
    fills = {c: float(train[c].median()) for c in ["distance_km", "prep_time_min", "rider_load"]}
    fills["weather"] = train["weather"].mode().iloc[0]
    tr, te = train.copy(), test.copy()
    for d in (tr, te):
        for c, v in fills.items():
            d[c] = d[c].fillna(v)
    assert tr[MISS_COLS].isna().sum().sum() == 0 and te[MISS_COLS].isna().sum().sum() == 0
    assert tr.isna().sum().sum() == 0 and te.isna().sum().sum() == 0, "missing values remain"
    return tr, te, fills