
import pandas as pd
import numpy as np

from sklearn.linear_model import Lasso, ElasticNet
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

from src.features import build_pipeline, training_freq_counts, eta_val_split

df = pd.read_csv("data/train.csv")
train, validation = eta_val_split(df)

X = train.drop(columns=["delivery_time_min"])
y = train["delivery_time_min"]

kf = KFold(n_splits=5, shuffle=True, random_state=42)
alphas = np.logspace(-4, 1, 8)

models = {
    "Lasso": lambda a: Lasso(alpha=a, max_iter=20000),
    "ElasticNet": lambda a: ElasticNet(
        alpha=a, l1_ratio=0.5, max_iter=20000
    ),
}

all_results = {}

for name, make_model in models.items():
    results = []

    for alpha in alphas:
        fold_rmse = []

        for fit_idx, val_idx in kf.split(X):
            fold_train = X.iloc[fit_idx].copy()
            fold_val = X.iloc[val_idx].copy()

            y_fit = y.iloc[fit_idx]
            y_val = y.iloc[val_idx]

            freq = training_freq_counts(fold_train)

            pipeline = build_pipeline(
                make_model(alpha), freq, linear=True
            )

            pipeline.fit(fold_train, y_fit)
            predictions = pipeline.predict(fold_val)

            rmse = np.sqrt(mean_squared_error(y_val, predictions))
            fold_rmse.append(rmse)

        results.append((alpha, np.mean(fold_rmse), np.std(fold_rmse)))

    all_results[name] = results

    print(f"\n{name} results:")
    for alpha, mean_rmse, std_rmse in results:
        print(
            f"alpha={alpha:.5f} | "
            f"CV RMSE={mean_rmse:.4f} | SD={std_rmse:.4f}"
        )

    best = min(results, key=lambda x: x[1])
    print("Best alpha:", best[0])
    print("Best CV RMSE:", round(best[1], 4))

