"""Feature engineering shared by training AND serving (one code path).

build_features(df, freq_counts) is the first step of every saved pipeline:
    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
so the training-set restaurant counts travel inside the pickled pipeline.

Leakage decisions (see reports/partB_eta_model.md):
  * prep_time_min (realised kitchen time) is NOT known when the estimate is shown -> excluded;
    the restaurant's typical prep time (restaurants.avg_prep_min) is known -> kept.
  * rider_load (orders already assigned to the rider) is known from the dispatch system at order time -> kept.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
TS_FORMAT = "%Y-%m-%d %H:%M"
PEAK_HOURS = (19, 21)                    # inclusive
DIST_BINS = [0, 3, 6, np.inf]            # short (0,3], medium (3,6], long (6,inf)
DIST_LABELS = ["short", "medium", "long"]

# columns the model needs in a request / data frame
REQUIRED_INPUT = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                  "rider_load", "weather", "payment_mode", "promo_used"]
NUM_COLS = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used", "rating", "avg_prep_min",
            "price_tier", "hour", "peak", "hour_sin", "hour_cos", "rest_freq", "dist_x_rain"]
CAT_COLS = ["city", "weather", "payment_mode", "cuisine", "dist_band"]


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(ROOT / "data" / "restaurants.csv")


def training_freq_counts(train):
    """{restaurant_id: number of training orders}; uses no target, computed once on the training set."""
    return train["restaurant_id"].value_counts().to_dict()


def eta_val_split(train):
    """The ONE ETA validation split (80/20, seed 42) used for every val_rmse, the RF comparison and XGB early stopping."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def build_features(df, freq_counts):
    """Raw order rows -> model features (numeric + categorical). Missing values are left for the pipeline."""
    base = df.reset_index(drop=True)
    rest = _restaurants()[["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]]
    out = base.merge(rest, on="restaurant_id", how="left")          # (a) join restaurants (row order kept)
    ts = pd.to_datetime(out["order_ts"], format=TS_FORMAT)
    out["hour"] = ts.dt.hour                                        # (b) hour and peak flag
    out["peak"] = out["hour"].between(*PEAK_HOURS).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)          # (c) cyclical hour
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["rest_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)   # (d) frequency encoding
    rainy = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["dist_x_rain"] = out["distance_km"] * rainy                 # (e) interaction feature
    out["dist_band"] = pd.cut(out["distance_km"], DIST_BINS, labels=DIST_LABELS)   # (e) binned feature
    for c in CAT_COLS:                                              # plain object columns, np.nan for missing
        s = out[c].astype(object)
        out[c] = s.where(out[c].notna(), np.nan)
    return out[NUM_COLS + CAT_COLS]


def make_preprocessor(linear):
    """Imputation + scaling + one-hot, all fitted on training data only.
    linear=True -> OneHotEncoder(drop='first') so the design matrix with an intercept has full column rank."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore",
                                          sparse_output=False))])
    return ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)])


def build_pipeline(model, freq_counts, linear=False):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
        ("model", model),
    ])