
import pandas as pd
import numpy as np

from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

from src.features import build_pipeline, training_freq_counts, eta_val_split

df = pd.read_csv("data/train.csv")
train, validation = eta_val_split(df)

X = train.drop(columns=["delivery_time_min"])
y = train["delivery_time_min"]

kf = KFold(n_splits=5, shuffle=True, random_state=42)
k_values = range(3, 32, 2)

results = []

for k in k_values:
    fold_rmse = []

    for fit_idx, val_idx in kf.split(X):
        fold_train = X.iloc[fit_idx].copy()
        fold_val = X.iloc[val_idx].copy()

        y_fit = y.iloc[fit_idx]
        y_val = y.iloc[val_idx]

        freq = training_freq_counts(fold_train)

        model = build_pipeline(
            KNeighborsRegressor(n_neighbors=k, n_jobs=-1),
            freq,
            linear=False,
        )

        model.fit(fold_train, y_fit)
        predictions = model.predict(fold_val)

        rmse = np.sqrt(mean_squared_error(y_val, predictions))
        fold_rmse.append(rmse)

    results.append((k, np.mean(fold_rmse), np.std(fold_rmse)))

for k, mean_rmse, std_rmse in results:
    print(f"k={k:2d} | CV RMSE={mean_rmse:.4f} | SD={std_rmse:.4f}")

best = min(results, key=lambda x: x[1])

print("\nBest k:", best[0])
print("Best CV RMSE:", round(best[1], 4))
print("CV standard deviation:", round(best[2], 4))
