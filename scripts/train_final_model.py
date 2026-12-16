from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import Lasso

from src.features import build_pipeline, training_freq_counts

# Project paths
ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
MODEL_PATH = ROOT / "models" / "lasso_eta_pipeline.joblib"
PREDICTION_PATH = ROOT / "data" / "predictions" / "eta_predictions.csv"

# Load datasets
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

TARGET = "delivery_time_min"

# Basic checks
if train[TARGET].isna().any():
    raise ValueError("Training target contains missing values.")

if test["order_id"].duplicated().any():
    raise ValueError("Test dataset contains duplicate order IDs.")

# Separate training features and target.
# Test target values, even if populated, are deliberately excluded.
X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

X_test = test.drop(columns=[TARGET])
order_ids = test["order_id"].copy()

# Learn restaurant frequency counts from labelled training data only.
freq_counts = training_freq_counts(train)

# Selected model configuration from validation and cross-validation.
model = Lasso(
    alpha=0.013894954943731374,
    max_iter=20000,
)

# Build and fit the complete pipeline on all labelled training rows.
pipeline = build_pipeline(
    model,
    freq_counts,
    linear=True,
)

print("Training final Lasso pipeline...")
pipeline.fit(X_train, y_train)

# Predict test rows without using their target values.
predictions = pipeline.predict(X_test)

# Save the fitted pipeline.
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pipeline, MODEL_PATH)

# Save predictions alongside original order IDs.
PREDICTION_PATH.parent.mkdir(parents=True, exist_ok=True)

output = pd.DataFrame({
    "order_id": order_ids,
    "predicted_delivery_time_min": predictions,
})

output.to_csv(PREDICTION_PATH, index=False)

# Final checks and summary.
print("\nFINAL MODEL TRAINING COMPLETE")
print("-" * 45)
print(f"Training rows: {len(X_train)}")
print(f"Test rows predicted: {len(X_test)}")
print(f"Missing predictions: {output['predicted_delivery_time_min'].isna().sum()}")
print(f"Prediction minimum: {predictions.min():.2f} minutes")
print(f"Prediction maximum: {predictions.max():.2f} minutes")
print(f"Prediction mean: {predictions.mean():.2f} minutes")
print(f"\nSaved model: {MODEL_PATH}")
print(f"Saved predictions: {PREDICTION_PATH}")
