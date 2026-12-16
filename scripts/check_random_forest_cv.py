
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

from src.features import (
    build_pipeline,
    training_freq_counts,
    eta_val_split,
)

# Load data and preserve the same 80/20 split.
df = pd.read_csv("data/train.csv")
train, validation = eta_val_split(df)

X = train.drop(columns=["delivery_time_min"])
y = train["delivery_time_min"]

# Same five-fold CV settings as the linear model experiments.
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# A small search over tree depth and minimum leaf size.
configs = [
    (None, 1),
    (None, 2),
    (15, 1),
    (15, 2),
    (25, 1),
    (25, 2),
]

results = []

for max_depth, min_samples_leaf in configs:
    fold_rmse = []

    for fit_idx, val_idx in kf.split(X):
        fold_train = X.iloc[fit_idx].copy()
        fold_val = X.iloc[val_idx].copy()

        y_fit = y.iloc[fit_idx]
        y_val = y.iloc[val_idx]

        # Learn restaurant frequencies only from this fold's training data.
        freq = training_freq_counts(fold_train)

        model = build_pipeline(
            RandomForestRegressor(
                n_estimators=200,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
                n_jobs=-1,
            ),
            freq,
            linear=False,
        )

        model.fit(fold_train, y_fit)
        predictions = model.predict(fold_val)

        rmse = np.sqrt(mean_squared_error(y_val, predictions))
        fold_rmse.append(rmse)

    mean_rmse = np.mean(fold_rmse)
    std_rmse = np.std(fold_rmse)

    results.append(
        (max_depth, min_samples_leaf, mean_rmse, std_rmse)
    )

    print(
        f"max_depth={str(max_depth):>4} | "
        f"min_samples_leaf={min_samples_leaf} | "
        f"CV RMSE={mean_rmse:.4f} | SD={std_rmse:.4f}"
    )

best = min(results, key=lambda x: x[2])

print("\nBest Random Forest configuration:")
print("max_depth:", best[0])
print("min_samples_leaf:", best[1])
print("CV RMSE:", round(best[2], 4))
print("CV SD:", round(best[3], 4))
