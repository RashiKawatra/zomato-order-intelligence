
import pandas as pd
import numpy as np

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from src.features import (
    build_pipeline,
    training_freq_counts,
    eta_val_split,
)

# Load data and use the same reserved 80/20 split.
df = pd.read_csv("data/train.csv")
train, validation = eta_val_split(df)

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

X_val = validation.drop(columns=["delivery_time_min"])
y_val = validation["delivery_time_min"]

# Frequency counts are learned from training data only.
freq = training_freq_counts(train)

# Best configurations selected using cross-validation.
models = {
    "Ridge": (
        Ridge(alpha=1.0),
        True,
    ),
    "Lasso": (
        Lasso(alpha=0.013894954943731374, max_iter=20000),
        True,
    ),
    "ElasticNet": (
        ElasticNet(
            alpha=0.0005179474679231213,
            l1_ratio=0.5,
            max_iter=20000,
        ),
        True,
    ),
    "KNN": (
        KNeighborsRegressor(n_neighbors=15, n_jobs=-1),
        False,
    ),
    "Random Forest": (
        RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        False,
    ),
}

results = []

for name, (model, linear) in models.items():

    pipeline = build_pipeline(
        model,
        freq,
        linear=linear,
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    mae = mean_absolute_error(y_val, predictions)
    r2 = r2_score(y_val, predictions)

    results.append((name, rmse, mae, r2))

# Sort by lowest validation RMSE.
results.sort(key=lambda x: x[1])

print("\nFINAL VALIDATION RESULTS")
print("-" * 65)
print(
    f"{'Model':<18} {'RMSE':>10} "
    f"{'MAE':>10} {'R2':>10}"
)
print("-" * 65)

for name, rmse, mae, r2 in results:
    print(
        f"{name:<18} {rmse:>10.4f} "
        f"{mae:>10.4f} {r2:>10.4f}"
    )

print("-" * 65)
print("\nBest validation model:", results[0][0])
