"""Part B, Stage 1: ETA regression experiment pipeline."""

import hashlib
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    Ridge,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (
    DIST_BINS,
    DIST_LABELS,
    build_pipeline,
    eta_val_split,
    training_freq_counts,
)
from src.report_utils import md_table

warnings.filterwarnings("ignore")

SEED = 42
TARGET = "delivery_time_min"

LOG_COLS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]

rows = []
FACT = {}
def rmse(y, predictions):
    return float(np.sqrt(mean_squared_error(y, predictions)))


def cv_eval(factory, X, y, kf):
    scores = -cross_val_score(
        factory(),
        X,
        y,
        cv=kf,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    return float(scores.mean()), float(scores.std())


def val_eval(factory, X_train, y_train, X_val, y_val):
    model = factory()
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    return rmse(y_val, predictions)


# Load datasets
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

X_test = test.drop(columns=[TARGET])
y_test = test[TARGET]

# One fixed ETA validation split
tr80, va20 = eta_val_split(train)

X80 = tr80.drop(columns=[TARGET])
y80 = tr80[TARGET]

Xva = va20.drop(columns=[TARGET])
yva = va20[TARGET]

# Restaurant frequency counts from the full training set
fc = training_freq_counts(train)

# Five-fold CV on the ENTIRE training dataset
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED,
)

# Dataset version
with open("data/train.csv", "rb") as file:
    DATA_VERSION = hashlib.sha256(file.read()).hexdigest()

print("Training rows:", len(train))
print("Validation rows:", len(va20))
print("Test rows:", len(test))
print("Data version:", DATA_VERSION)
def add_run(model_name, params, factory, notes=""):
    cv_mean, cv_std = cv_eval(
        factory,
        X_train,
        y_train,
        kf,
    )

    validation_rmse = val_eval(
        factory,
        X80,
        y80,
        Xva,
        yva,
    )

    run_id = f"R{len(rows) + 1:02d}"

    row = {
        "run_id": run_id,
        "model": model_name,
        "data_version": DATA_VERSION,
        "params_json": json.dumps(params, sort_keys=True),
        "cv_rmse_mean": cv_mean,
        "cv_rmse_std": cv_std,
        "val_rmse": validation_rmse,
        "test_rmse": np.nan,
        "test_mae": np.nan,
        "test_r2": np.nan,
        "notes": notes,
    }

    rows.append(row)
    FACT[run_id] = factory

    print(
        f"{run_id} | {model_name:<12} "
        f"| CV RMSE: {cv_mean:.4f} "
        f"| Validation RMSE: {validation_rmse:.4f}"
    )
    # --------------------------------------------------
# 1. Baseline model
# --------------------------------------------------

add_run(
    "baseline_mean",
    {"strategy": "mean"},
    lambda: build_pipeline(
        DummyRegressor(strategy="mean"), fc, True
    ),
    notes="Training mean baseline",
)


# --------------------------------------------------
# 2. Linear Regression
# --------------------------------------------------

add_run(
    "linear",
    {},
    lambda: build_pipeline(
        LinearRegression(), fc, True
    ),
    notes="Ordinary linear regression",
)


# --------------------------------------------------
# 3. kNN: choose k using 5-fold CV
# --------------------------------------------------

knn_results = []

for k in range(3, 32, 2):

    factory = lambda k=k: build_pipeline(
        KNeighborsRegressor(n_neighbors=k),
        fc,
        False,
    )

    cv_mean, cv_std = cv_eval(
        factory, X_train, y_train, kf
    )

    knn_results.append({
        "k": k,
        "cv_rmse_mean": cv_mean,
        "cv_rmse_std": cv_std,
    })

knn_df = pd.DataFrame(knn_results)

best_k = int(
    knn_df.loc[
        knn_df["cv_rmse_mean"].idxmin(), "k"
    ]
)

add_run(
    "knn",
    {"n_neighbors": best_k},
    lambda: build_pipeline(
        KNeighborsRegressor(n_neighbors=best_k),
        fc,
        False,
    ),
    notes="Best k selected from odd values 3 to 31",
)

print("\nkNN CV results:")
print(knn_df.to_string(index=False))
print("Best k:", best_k)
# --------------------------------------------------
# 4. Randomized Search: kNN
# --------------------------------------------------

rs = RandomizedSearchCV(
    estimator=build_pipeline(
        KNeighborsRegressor(),
        fc,
        False,
    ),
    param_distributions={
        "model__n_neighbors": list(range(3, 32, 2)),
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    },
    n_iter=20,
    cv=kf,
    scoring="neg_root_mean_squared_error",
    random_state=SEED,
    refit=False,
    n_jobs=1,
)

print("\nRunning kNN randomized search...")
rs.fit(X_train, y_train)

# Extract the three best configurations
results = pd.DataFrame(rs.cv_results_)
results = results.sort_values("rank_test_score").head(3)

for rank, (_, result) in enumerate(results.iterrows(), start=1):

    params = {
        key.replace("model__", ""): value
        for key, value in result["params"].items()
    }

    cv_result = (
        -float(result["mean_test_score"]),
        float(result["std_test_score"]),
    )

    factory = lambda params=params: build_pipeline(
        KNeighborsRegressor(**params),
        fc,
        False,
    )

    add_run(
        "knn_random",
        params,
        factory,
        notes=f"Randomized search, 20 configurations, rank {rank}",
    )

print("Randomized configurations tested:", len(rs.cv_results_["params"]))
# --------------------------------------------------
# 5. Exhaustive Grid Search: Ridge
# --------------------------------------------------

print("\nRunning Ridge grid search...")

gs_ridge = GridSearchCV(
    build_pipeline(Ridge(), fc, True),
    {
        "model__alpha": np.logspace(-3, 3, 13)
    },
    cv=kf,
    scoring="neg_root_mean_squared_error",
    refit=False,
    n_jobs=1,
)

gs_ridge.fit(X_train, y_train)

ridge_results = pd.DataFrame(gs_ridge.cv_results_)
ridge_results = ridge_results.sort_values("rank_test_score").head(3)

for rank, (_, result) in enumerate(ridge_results.iterrows(), start=1):
    params = {
        key.replace("model__", ""): value
        for key, value in result["params"].items()
    }

    factory = lambda params=params: build_pipeline(
        Ridge(**params), fc, True
    )

    add_run(
        "ridge",
        params,
        factory,
        notes=f"13-alpha exhaustive grid, rank {rank}",
    )


# --------------------------------------------------
# 6. Lasso Grid Search
# --------------------------------------------------

print("\nRunning Lasso grid search...")

gs_lasso = GridSearchCV(
    build_pipeline(Lasso(max_iter=20000), fc, True),
    {
        "model__alpha": np.logspace(-4, 0, 29)
    },
    cv=kf,
    scoring="neg_root_mean_squared_error",
    refit=False,
    n_jobs=1,
)

gs_lasso.fit(X_train, y_train)

lasso_results = pd.DataFrame(gs_lasso.cv_results_)
lasso_results = lasso_results.sort_values("rank_test_score").head(3)

for rank, (_, result) in enumerate(lasso_results.iterrows(), start=1):
    params = {
        key.replace("model__", ""): value
        for key, value in result["params"].items()
    }

    factory = lambda params=params: build_pipeline(
        Lasso(max_iter=20000, **params), fc, True
    )

    add_run(
        "lasso",
        params,
        factory,
        notes=f"29-alpha grid, rank {rank}",
    )


# --------------------------------------------------
# 7. ElasticNet Grid Search
# --------------------------------------------------

print("\nRunning ElasticNet grid search...")

gs_elastic = GridSearchCV(
    build_pipeline(ElasticNet(max_iter=20000), fc, True),
    {
        "model__alpha": np.logspace(-4, 0, 9),
        "model__l1_ratio": [0.2, 0.5, 0.8],
    },
    cv=kf,
    scoring="neg_root_mean_squared_error",
    refit=False,
    n_jobs=1,
)

gs_elastic.fit(X_train, y_train)

best_elastic = gs_elastic.best_params_

elastic_params = {
    key.replace("model__", ""): value
    for key, value in best_elastic.items()
}

add_run(
    "elasticnet",
    elastic_params,
    lambda: build_pipeline(
        ElasticNet(max_iter=20000, **elastic_params),
        fc,
        True,
    ),
    notes="Grid over alpha and l1_ratio",
)
# --------------------------------------------------
# 8. Random Forest with OOB scoring
# --------------------------------------------------

print("\nRunning Random Forest...")

rf_params = {
    "n_estimators": 200,
    "min_samples_leaf": 10,
    "max_features": 0.5,
}

rf_factory = lambda: build_pipeline(
    RandomForestRegressor(
        **rf_params,
        oob_score=True,
        random_state=SEED,
        n_jobs=1,
    ),
    fc,
    False,
)

add_run(
    "random_forest",
    rf_params,
    rf_factory,
    notes="Random Forest with OOB scoring",
)

# Fit on the 80% sub-training partition
rf80 = rf_factory().fit(X80, y80)

rf_oob = rf80["model"].oob_score_
rf_val_r2 = r2_score(yva, rf80.predict(Xva))

print("RF OOB R2:", round(rf_oob, 4))
print("RF validation R2:", round(rf_val_r2, 4))


# --------------------------------------------------
# 9. XGBoost with validation-based early stopping
# --------------------------------------------------

print("\nRunning XGBoost early stopping...")

xgb_base = {
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": SEED,
    "tree_method": "hist",
    "n_jobs": 1,
}

# Fit preprocessing on the 80% sub-training data only
preprocessor = build_pipeline(
    XGBRegressor(**xgb_base),
    fc,
    False,
)[:-1]

Xt = preprocessor.fit_transform(X80)
Xv = preprocessor.transform(Xva)

xgb_early = XGBRegressor(
    n_estimators=2000,
    early_stopping_rounds=50,
    eval_metric="rmse",
    **xgb_base,
)

xgb_early.fit(
    Xt,
    y80,
    eval_set=[(Xv, yva)],
    verbose=False,
)

best_iteration = int(xgb_early.best_iteration) + 1

print("XGBoost best iteration:", best_iteration)

xgb_params = {
    **xgb_base,
    "n_estimators": best_iteration,
}

add_run(
    "xgboost",
    xgb_params,
    lambda: build_pipeline(
        XGBRegressor(**xgb_params),
        fc,
        False,
    ),
    notes=f"Early stopping on validation split; best iteration {best_iteration}",
)
# --------------------------------------------------
# 10. Select model using CV RMSE
# --------------------------------------------------

print("\nSelecting the final model...")

assert len(rows) >= 12, "At least 12 experiment runs are required."

log = pd.DataFrame(rows)

# Exclude baseline and XGBoost from final selection:
# baseline is a reference model;
# XGBoost's iteration count was selected using validation.
candidates = log[
    ~log["model"].isin(["baseline_mean", "xgboost"])
]

chosen = candidates.loc[
    candidates["cv_rmse_mean"].idxmin()
]

print("Selected run:", chosen["run_id"])
print("Selected model:", chosen["model"])
print("Selected parameters:", chosen["params_json"])
print("Selected CV RMSE:", round(chosen["cv_rmse_mean"], 4))
print("Selected validation RMSE:", round(chosen["val_rmse"], 4))


# --------------------------------------------------
# 11. Refit selected model on all training data
# --------------------------------------------------

print("\nRefitting on all training rows...")

final_factory = FACT[chosen["run_id"]]
final_model = final_factory()

final_model.fit(X_train, y_train)


# --------------------------------------------------
# 12. Evaluate on test set ONCE
# --------------------------------------------------

print("\nEvaluating the selected model on the test set...")

predictions = final_model.predict(X_test)

final_rmse = rmse(y_test, predictions)
final_mae = float(mean_absolute_error(y_test, predictions))
final_r2 = float(r2_score(y_test, predictions))

print("FINAL TEST RESULTS")
print("------------------")
print("RMSE:", round(final_rmse, 4))
print("MAE:", round(final_mae, 4))
print("R2:", round(final_r2, 4))


# --------------------------------------------------
# 13. Create FINAL experiment log row
# --------------------------------------------------

final_row = {
    "run_id": "FINAL",
    "model": chosen["model"],
    "data_version": DATA_VERSION,
    "params_json": chosen["params_json"],
    "cv_rmse_mean": chosen["cv_rmse_mean"],
    "cv_rmse_std": chosen["cv_rmse_std"],
    "val_rmse": chosen["val_rmse"],
    "test_rmse": final_rmse,
    "test_mae": final_mae,
    "test_r2": final_r2,
    "notes": (
        f"Selected run {chosen['run_id']}; "
        "refitted on all training rows; test evaluated once."
    ),
}

log = pd.concat(
    [log, pd.DataFrame([final_row])],
    ignore_index=True,
)

log = log[LOG_COLS]

os.makedirs("experiments", exist_ok=True)

log.to_csv(
    "experiments/experiment_log.csv",
    index=False,
)

# Verify experiment log requirements
assert log["test_rmse"].notna().sum() == 1
assert log["test_mae"].notna().sum() == 1
assert log["test_r2"].notna().sum() == 1
assert (log["run_id"] == "FINAL").sum() == 1
assert log["data_version"].nunique() == 1
assert len(DATA_VERSION) == 64

print("\nExperiment log saved successfully.")


# --------------------------------------------------
# 14. Save final model
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(
    final_model,
    "models/eta_pipeline.joblib",
    compress=3,
)

model_size = (
    os.path.getsize("models/eta_pipeline.joblib") / 1e6
)

assert model_size < 25, "Model exceeds 25 MB."

print("Saved model: models/eta_pipeline.joblib")
print("Model size:", round(model_size, 3), "MB")


# --------------------------------------------------
# 15. Verify saved model
# --------------------------------------------------

reloaded_model = joblib.load(
    "models/eta_pipeline.joblib"
)

reloaded_predictions = reloaded_model.predict(
    X_test.head(5)
)

assert np.allclose(
    reloaded_predictions,
    predictions[:5],
)

print("Saved model reload verification passed.")


# --------------------------------------------------
# 16. Save final report fragment
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)

report = []

report.append("# Part B, Stage 1 - Final ETA Evaluation\n")

report.append(
    "## Evaluation protocol\n\n"
    "- Five-fold cross-validation was performed on the full training dataset.\n"
    "- The separate 80/20 split was used for validation RMSE, "
    "Random Forest OOB comparison and XGBoost early stopping.\n"
    "- The final selected model was refitted on all training rows.\n"
    "- Test metrics were calculated once for the selected model.\n"
)

report.append("## kNN cross-validation results\n")
report.append(md_table(knn_df))

report.append("\n## Random Forest comparison\n")
report.append(
    f"\nOOB R-squared: **{rf_oob:.4f}**\n\n"
    f"Validation R-squared: **{rf_val_r2:.4f}**\n"
)

report.append("## XGBoost early stopping\n")
report.append(
    f"\nBest iteration: **{best_iteration}**\n"
)
report.append("## Final model selection\n")
report.append("## Model comparison\n")

comparison_df = pd.DataFrame(rows)
comparison_df = comparison_df[comparison_df["run_id"] != "FINAL"]

comparison_lines = [
    "| Run | Model | CV RMSE | CV SD | Validation RMSE |",
    "|---|---|---:|---:|---:|",
]

for _, r in comparison_df.iterrows():
    comparison_lines.append(
        f"| {r['run_id']} | {r['model']} | "
        f"{r['cv_rmse_mean']:.4f} | "
        f"{r['cv_rmse_std']:.4f} | "
        f"{r['val_rmse']:.4f} |"
    )

report.append("\n".join(comparison_lines) + "\n")
report.append(
    f"\nSelected run: **{chosen['run_id']}**\n\n"
    f"Selected model: **{chosen['model']}**\n\n"
    f"Parameters: `{chosen['params_json']}`\n\n"
    f"CV RMSE: **{chosen['cv_rmse_mean']:.4f}**\n\n"
    f"Validation RMSE: **{chosen['val_rmse']:.4f}**\n"
)

report.append("## Final test results\n")
report.append(
    f"\n- Test RMSE: **{final_rmse:.4f} minutes**\n"
    f"- Test MAE: **{final_mae:.4f} minutes**\n"
    f"- Test R-squared: **{final_r2:.4f}**\n"
)

report.append("## Experiment log\n")
report.append(
    "\nThe complete experiment log is saved at "
    "`experiments/experiment_log.csv`.\n"
)

report.append(
    f"\nTraining data SHA-256: `{DATA_VERSION}`\n"
)

report.append("## Saved model\n")
report.append(
    f"\n- File: `models/eta_pipeline.joblib`\n"
    f"- Size: {model_size:.3f} MB\n"
)

with open(
        "reports/partB_eta_final_results.md",
    "w",
    encoding="utf-8",
) as file:
    file.write("\n".join(report))

print("\nAll ETA Stage 1 artefacts generated successfully.")