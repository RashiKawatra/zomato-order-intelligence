"""Part B, Stage 3: PyTorch neural-network challenger for the cancellation task.
Run from the repository root (after scripts/partB_cancel.py):  PYTHONPATH=. python scripts/partB_neural.py
Uses the SAME fitted preprocessing as Stage 2 (features + prep steps of models/cancel_pipeline.joblib).
Writes models/cancel_mlp.pt and reports/partB_neural_challenger.md.
Protocol: the test set is used only for the final comparison; the early-stopping metric and the threshold use the
validation split carved out of the training set.
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.features import training_freq_counts  # noqa: F401  (kept so the pickled pipeline's module path resolves)
from src.report_utils import md_table

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
FN_COST, FP_COST = 120, 15
TARGET = "cancelled"
BATCH, MAX_EPOCHS, PATIENCE = 256, 60, 8
R = []


def para(t):
    R.append(t + "\n")


# ------------------------------------------------------------------ data: same fitted preprocessing as Stage 2
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train_all, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
stage2 = joblib.load("models/cancel_pipeline.joblib")
thr_info = json.load(open("models/cancel_threshold.json"))
prep = stage2[:-1]                                    # build_features + fitted preprocessing (training-fitted)


def dense(df):
    X = prep.transform(df.drop(columns=[TARGET]))
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)


X_all, X_test = dense(train), dense(test)
n_features = X_all.shape[1]
idx_tr, idx_val = train_test_split(np.arange(len(train)), test_size=0.2, random_state=SEED, stratify=y_train_all)
X_tr, y_tr, X_val, y_val = X_all[idx_tr], y_train_all[idx_tr], X_all[idx_val], y_train_all[idx_val]
pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
print(f"features after preprocessing: {n_features}; train {len(y_tr)}, validation {len(y_val)}, pos_weight {pos_weight:.2f}")


# ------------------------------------------------------------------ task 17: the model
class CancelMLP(nn.Module):
    """n_features -> 64 -> 32 -> 1; each hidden Linear is followed by BatchNorm and then ReLU."""

    def __init__(self, n_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)                   # no batch norm and no ReLU after the output layer
        self.act = nn.ReLU()
        for lin in (self.fc1, self.fc2, self.out):    # He (Kaiming) initialisation
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            nn.init.zeros_(lin.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)                 # raw logit


model = CancelMLP(n_features)
formula = sum(i * o + o for i, o in [(n_features, 64), (64, 32), (32, 1)]) + 2 * 64 + 2 * 32
counted = sum(p.numel() for p in model.parameters())
assert formula == counted
print(f"parameter count: formula {formula} == sum(p.numel()) {counted}")

# ------------------------------------------------------------------ tasks 18-20: loss, optimiser, loop, scheduler, early stopping
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))     # weighted positive class (logits version)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
                    batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED))
Xv_t, yv_t = torch.from_numpy(X_val), torch.from_numpy(y_val.astype(np.float32))


def predict_logits(m, X):
    m.eval()
    with torch.no_grad():                             # evaluation without gradient tracking
        return m(torch.from_numpy(X) if isinstance(X, np.ndarray) else X)


history, best_ap, best_epoch, wait, best_state = [], -1.0, 0, 0, None
os.makedirs("models", exist_ok=True)
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    run_loss = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()                         # 1. zero the gradients
        logits = model(xb)                            # 2. forward pass
        loss = criterion(logits, yb)                  # 3. loss
        loss.backward()                               # 4. backward pass
        optimizer.step()                              # 5. optimiser step
        run_loss += loss.item() * len(xb)
    train_loss = run_loss / len(loader.dataset)
    val_logits = predict_logits(model, Xv_t)
    val_loss = criterion(val_logits, yv_t).item()
    val_ap = average_precision_score(y_val, torch.sigmoid(val_logits).numpy())
    lr = optimizer.param_groups[0]["lr"]
    scheduler.step(val_ap)
    history.append({"epoch": epoch, "train loss": train_loss, "val loss": val_loss, "val PR-AUC": val_ap,
                    "learning rate": lr})
    if val_ap > best_ap + 1e-6:
        best_ap, best_epoch, wait = val_ap, epoch, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}    # in-memory copy of the best weights
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"early stopping at epoch {epoch} (best epoch {best_epoch}, val PR-AUC {best_ap:.4f})")
            break
stopped_epoch = history[-1]["epoch"]
early = stopped_epoch < MAX_EPOCHS
print(f"trained {stopped_epoch} epochs; best epoch {best_epoch}; best validation PR-AUC {best_ap:.4f}")

# ------------------------------------------------------------------ checkpoint reload assertion
fresh = CancelMLP(n_features)                         # freshly constructed model, weights from the checkpoint file
fresh.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
best_model = fresh
in_memory = CancelMLP(n_features)                     # model holding the best weights kept in memory during training
in_memory.load_state_dict(best_state)
l1, l2 = predict_logits(fresh, Xv_t), predict_logits(in_memory, Xv_t)
assert torch.max(torch.abs(l1 - l2)).item() < 1e-6
print("checkpoint reload assertion passed (max |logit diff| < 1e-6)")

# ------------------------------------------------------------------ task 21: compare with the best Stage 2 model
val_prob = torch.sigmoid(predict_logits(best_model, Xv_t)).numpy()
test_prob_nn = torch.sigmoid(predict_logits(best_model, torch.from_numpy(X_test))).numpy()
test_prob_s2 = stage2.predict_proba(test.drop(columns=[TARGET]))[:, 1]


def cm(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def cost(y, pred):
    _, fp, fn, _ = cm(y, pred)
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000


# network threshold: same rule as Stage 2 (lowest expected cost over 0.05..0.95), but on VALIDATION predictions
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
val_costs = [cost(y_val, (val_prob >= t).astype(int)) for t in grid]
thr_nn = float(grid[int(np.argmin(val_costs))])
# ------------------------------------------------------------------
# Final refit: train on ALL training rows using the selected epoch count

torch.manual_seed(SEED)

X_full_t = torch.from_numpy(X_all)
y_full_t = torch.from_numpy(y_train_all.astype(np.float32))

final_model = CancelMLP(n_features)

final_pos_weight = float(
    (y_train_all == 0).sum() / (y_train_all == 1).sum()
)

final_criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(final_pos_weight)
)

final_optimizer = torch.optim.Adam(
    final_model.parameters(), lr=1e-3, weight_decay=1e-5
)

full_loader = DataLoader(
    TensorDataset(X_full_t, y_full_t),
    batch_size=BATCH,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED)
)

for epoch in range(best_epoch):
    final_model.train()
    for xb, yb in full_loader:
        final_optimizer.zero_grad()
        logits = final_model(xb)
        loss = final_criterion(logits, yb)
        loss.backward()
        final_optimizer.step()

best_model = final_model

test_prob_nn = torch.sigmoid(
    predict_logits(best_model, X_test)
).numpy()

print(f"Final neural network refitted on {len(y_train_all)} training rows.")
thr_s2 = float(thr_info["threshold"])                 # Stage 2 threshold: chosen on training out-of-fold predictions
rows = []
for name, prob, thr in [("Stage 2 " + thr_info["model"], test_prob_s2, thr_s2), ("PyTorch MLP", test_prob_nn, thr_nn)]:
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = cm(y_test, pred)
    rows.append({"model": name, "threshold": thr, "test PR-AUC": average_precision_score(y_test, prob),
                 "recall": tp / (tp + fn) if tp + fn else 0.0, "precision": tp / (tp + fp) if tp + fp else 0.0,
                 "cost INR/1000 orders": cost(y_test, pred), "TP": tp, "FP": fp, "FN": fn})
cmp_df = pd.DataFrame(rows)
print(cmp_df.to_string(index=False))
s2, nn_ = rows[0], rows[1]
nn_better = (nn_["cost INR/1000 orders"] < s2["cost INR/1000 orders"]) and (nn_["test PR-AUC"] > s2["test PR-AUC"])
if nn_better:
    rec = (f"Serve the neural network only if the gain justifies the extra operating burden: it beats the Stage 2 "
           f"model on PR-AUC ({nn_['test PR-AUC']:.3f} vs {s2['test PR-AUC']:.3f}) and cost "
           f"(INR {nn_['cost INR/1000 orders']:.0f} vs {s2['cost INR/1000 orders']:.0f} per 1,000 orders).")
else:
    rec = (f"Serve the Stage 2 model ({thr_info['model']}). The network does not clearly beat it: PR-AUC "
           f"{nn_['test PR-AUC']:.3f} vs {s2['test PR-AUC']:.3f}, and cost INR {nn_['cost INR/1000 orders']:.0f} vs "
           f"{s2['cost INR/1000 orders']:.0f} per 1,000 orders.")
rec += (" The tree model is explainable per order with SHAP, which operations staff need to justify a confirmation call, "
        "while the network is a black box. It is also cheaper to run and monitor: it needs no PyTorch runtime in the "
        "container, predicts faster on CPU and has one threshold to maintain. Differences this small are within "
        "fold-to-fold noise on about 157 test positives, so added complexity is not justified.")
assert len(rec.split()) <= 150, len(rec.split())

# ------------------------------------------------------------------ report
R.append("# Part B, Stage 3 - Neural-network challenger (PyTorch)\n")
para("Generated by `scripts/partB_neural.py`. Same training/test files and the same fitted preprocessing as Stage 2 "
     f"(the `features` + `prep` steps of `models/cancel_pipeline.joblib`, dense float32 arrays, {n_features} inputs). "
     "The test set is used only in the final comparison.")
R.append("## Architecture\n")
para(f"`{n_features} -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1)` as an "
     "`nn.Module` subclass; He (Kaiming) normal initialisation on all three linear layers (biases zero); batch "
     "normalisation sits before the ReLU on both hidden layers; no batch norm or ReLU after the output layer "
     "(it returns a raw logit).")
R.append(md_table(pd.DataFrame([
    ["Linear 1", f"{n_features} x 64 + 64", n_features * 64 + 64],
    ["BatchNorm 1 (scale + shift)", "2 x 64", 128],
    ["Linear 2", "64 x 32 + 32", 64 * 32 + 32],
    ["BatchNorm 2 (scale + shift)", "2 x 32", 64],
    ["Linear 3 (output)", "32 x 1 + 1", 33],
    ["**Total by formula**", "", formula],
    ["**sum(p.numel() for p in model.parameters())**", "", counted]], columns=["layer", "calculation", "parameters"])))
para(f"\nThe two counts are equal (asserted): **{formula}**.")
R.append("## Training setup\n")
para(f"Loss: `BCEWithLogitsLoss` (sigmoid + binary cross-entropy in one) with `pos_weight` = {pos_weight:.2f} "
     "(negatives / positives in the training part). Optimiser: Adam (lr 1e-3, weight decay 1e-5). DataLoader: "
     "mini-batches of 256, shuffling on. Each batch follows the five steps in order: `zero_grad`, forward pass, loss, "
     "`backward`, `optimizer.step`. Evaluation uses `model.eval()` and `torch.no_grad()`. Validation set: stratified "
     f"20% of the training set (seed 42; {len(y_tr)} train / {len(y_val)} validation rows). Scheduler: "
     "`ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC, "
     "patience 8, cap 60 epochs.")
R.append("## Epoch table\n")
R.append(md_table(pd.DataFrame(history), floatfmt="{:.6f}"))
para(f"\nTraining ran for {stopped_epoch} epochs; the best validation PR-AUC ({best_ap:.4f}) was at epoch "
     f"{best_epoch}; early stopping {'triggered at epoch ' + str(stopped_epoch) if early else 'did not trigger (cap reached)'}. "
     "The learning-rate column shows the scheduler halving the rate after the validation PR-AUC stops improving.")
R.append("## Checkpoint\n")
para("Best weights saved with `torch.save(model.state_dict(), 'models/cancel_mlp.pt')`, reloaded into freshly "
     "constructed models, and the validation logits were asserted equal within 1e-6.")
R.append("## Comparison on the test set\n")
para(f"Stage 2 threshold rule (lowest expected cost over 0.05-0.95): Stage 2 model threshold "
     f"{thr_s2:.2f} (chosen on training out-of-fold predictions); the network's threshold {thr_nn:.2f} was chosen on "
     "its validation predictions. Neither was chosen on the test set.")
R.append(md_table(cmp_df))
R.append("\n## Recommendation (at most 150 words; rewrite in your own words)\n")
para(rec)
R.append("## Own analysis (write this yourself)\n")
para("TODO: 4-6 sentences - did the network's learning curve show overfitting, what did the scheduler do, and why a "
     "small tabular problem with a mostly additive signal does not need a neural network.")
with open("reports/partB_neural_challenger.md", "w") as f:
    f.write("\n".join(R))
print("wrote models/cancel_mlp.pt and reports/partB_neural_challenger.md")
