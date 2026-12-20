"""Part E responsible AI: city-wise fairness, privacy classification, human-oversight bands, model cards, decision records.
Run:  PYTHONPATH=. python scripts/partE_responsible_ai.py
Writes sections of reports/partE_serving_and_responsible_ai.md and docs/model_card_eta.md, docs/model_card_cancel_risk.md,
docs/decisions.md. Every number comes from the saved models and data; prose marked 'rewrite' is yours to put in your own words.
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.report_utils import md_table, update_section

warnings.filterwarnings("ignore")
REPORT, TITLE = "reports/partE_serving_and_responsible_ai.md", "# Part E - Serving, MLOps and responsible AI"
SEED = 42
FN_COST, FP_COST = 120, 15
CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
thr_info = json.load(open("models/cancel_threshold.json"))
T = float(thr_info["threshold"])
y = test["cancelled"].to_numpy()
p = cancel.predict_proba(test)[:, 1]
flag = (p >= T).astype(int)

# ------------------------------------------------------------------ (i) fairness at the chosen threshold, by city
rows = []
for c in CITIES:
    m = (test["city"] == c).to_numpy()
    tp = int(((flag == 1) & (y == 1) & m).sum()); fp = int(((flag == 1) & (y == 0) & m).sum())
    fn = int(((flag == 0) & (y == 1) & m).sum()); tn = int(((flag == 0) & (y == 0) & m).sum())
    rows.append({"city": c, "orders": int(m.sum()), "actual cancellations": tp + fn,
                 "selection rate": (tp + fp) / m.sum(), "TPR (recall)": tp / (tp + fn) if tp + fn else np.nan,
                 "FPR": fp / (fp + tn) if fp + tn else np.nan, "precision": tp / (tp + fp) if tp + fp else np.nan})
fdf = pd.DataFrame(rows)
dpd = fdf["selection rate"].max() - fdf["selection rate"].min()
eod = fdf["TPR (recall)"].max() - fdf["TPR (recall)"].min()
ratio = fdf["selection rate"].min() / fdf["selection rate"].max()
print(fdf.round(4).to_string(index=False))
print(f"demographic parity difference {dpd:.4f}; equal opportunity difference {eod:.4f}; selection ratio {ratio:.4f}")
lo, hi = fdf.loc[fdf["selection rate"].idxmin(), "city"], fdf.loc[fdf["selection rate"].idxmax(), "city"]
fair_txt = (f"Threshold used: **{T}** (the saved cost-optimal threshold), applied to the {len(test)} test orders. City is "
            "the only group attribute in the data (it can proxy for income or neighbourhood).\n\n" + md_table(fdf) +
            f"\n\n- Demographic parity difference (max - min selection rate): **{dpd:.4f}**\n"
            f"- Equal-opportunity difference (max - min true-positive rate): **{eod:.4f}**\n"
            f"- Selection ratio (lowest / highest selection rate): **{ratio:.4f}** "
            f"({'below 0.80: FLAGGED' if ratio < 0.8 else 'not below 0.80: not flagged'}); lowest in {lo}, highest in {hi}.\n\n"
            f"**Interpretation (rewrite in your own words):** the selection ratio is {ratio:.2f}, "
            f"{'below the 0.80 guideline, so the check flags a disparity' if ratio < 0.8 else 'above the 0.80 guideline'}; "
            f"the true-positive rates range from {fdf['TPR (recall)'].min():.2f} to {fdf['TPR (recall)'].max():.2f}. Each city has only "
            f"{int(fdf['actual cancellations'].min())}-{int(fdf['actual cancellations'].max())} actual cancellations in the test set, so a true-positive rate "
            "has a sampling error of roughly 8-10 percentage points and the equal-opportunity gap may be partly noise. City is one of "
            "the model's input features, so it can use it directly; whether the gaps come from the city itself or from each city's "
            "mix of distance, load and weather was not tested here, and that would be the first check before changing anything.\n\n"
            "**Mitigation and trade-off:** choose a separate cost-optimal threshold per city (or equalise true-positive rates) "
            "on out-of-fold training predictions. This narrows the gaps but gives different customers different thresholds, "
            "adds a tuning burden on very small samples and can raise the overall expected cost, so it should be adopted only "
            "if the monitored gap stays large across several weeks of data.")
update_section(REPORT, "fairness", "## 5. Responsible AI\n\n### (i) Fairness by city\n\n" + fair_txt, TITLE)

# ------------------------------------------------------------------ (ii) privacy classification
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"
priv = [
    ("orders.csv", "order_id", D, "unique key of one transaction; links to a person through customer_id", "never log; use only inside the pipeline"),
    ("orders.csv", "customer_id", D, "pseudonymous key that points at one customer", "never log; drop before sharing data"),
    ("orders.csv", "restaurant_id", N, "identifies a business, not a customer", "may be logged"),
    ("orders.csv", "order_ts", Q, "exact time plus place can single out an order", "round to the hour before any export"),
    ("orders.csv", "city", Q, "coarse location; combines with other fields", "keep (needed by the model); do not log"),
    ("orders.csv", "items", N, "basket size", "may be logged in aggregate"),
    ("orders.csv", "order_value_inr", Q, "unusually large baskets are distinctive", "bucket before sharing"),
    ("orders.csv", "distance_km", Q, "proxy for the customer's location", "do not log row-level"),
    ("orders.csv", "prep_time_min", N, "kitchen process measure", "may be logged"),
    ("orders.csv", "rider_load", N, "operational measure", "may be logged"),
    ("orders.csv", "weather", N, "environmental", "may be logged"),
    ("orders.csv", "payment_mode", N, "category with 4 values", "may be logged in aggregate"),
    ("orders.csv", "promo_used", N, "binary flag", "may be logged in aggregate"),
    ("orders.csv", "delivery_time_min", N, "operational outcome", "may be logged"),
    ("orders.csv", "cancelled", N, "behavioural outcome, not identifying alone", "log only as a prediction flag"),
    ("orders.csv", "refund_issued", N, "post-outcome flag", "not a model input"),
    ("restaurants.csv", "restaurant_id", N, "business identifier", "may be logged"),
    ("restaurants.csv", "cuisine", N, "business attribute", "may be logged"),
    ("restaurants.csv", "rating", N, "business attribute", "may be logged"),
    ("restaurants.csv", "avg_prep_min", N, "business attribute", "may be logged"),
    ("restaurants.csv", "price_tier", N, "business attribute", "may be logged"),
    ("customers.csv", "customer_id", D, "key of one customer", "never log"),
    ("customers.csv", "city", Q, "coarse location", "do not log"),
    ("customers.csv", "monthly_orders", Q, "behavioural fingerprint when combined", "aggregate before sharing"),
    ("customers.csv", "avg_order_value_inr", Q, "behavioural fingerprint when combined", "aggregate before sharing"),
    ("customers.csv", "promo_share", N, "ratio, weak signal alone", "aggregate before sharing"),
    ("customers.csv", "late_night_share", Q, "reveals daily routine when combined", "aggregate before sharing"),
    ("interactions.csv", "user_id", D, "pseudonymous panel id of one person", "never log"),
    ("interactions.csv", "restaurant_id", N, "business identifier", "may be logged"),
    ("interactions.csv", "rating", N, "single rating; a full rating history can re-identify", "do not export per user"),
    ("tickets.csv", "ticket_id", D, "unique key of one support case", "never log"),
    ("tickets.csv", "text", Q, "free text may contain names, phone numbers or addresses", "mask personal data (output guard) before storing"),
    ("tickets.csv", "category", N, "one of six labels", "may be logged"),
    ("anomaly_truth.csv", "order_id", D, "transaction key", "never log"),
    ("help_center.json", "doc_id", N, "policy identifier", "may be logged (sources)"),
    ("help_center.json", "text", N, "public policy text", "may be logged"),
    ("golden_set.json", "question", N, "evaluation question (synthetic)", "may be logged"),
    ("golden_set.json", "expected_doc_id", N, "policy identifier", "may be logged"),
]
pdf_ = pd.DataFrame(priv, columns=["file", "column / key", "classification", "reason", "decision"])
priv_txt = (md_table(pdf_) + "\n\n**Prediction logs: store no identifiers at all.** `logs/predictions.jsonl` keeps only timestamp, "
            "model version, endpoint, prediction, confidence and latency; the request body, customer ids, order ids and free "
            "text are never written, because the logs are not needed to link a prediction back to a person and every stored "
            "identifier adds risk. If identifiers were ever needed for debugging they should be pseudonymised, not stored raw.\n\n"
            "- *Pseudonymisation* replaces an identifier with a token (for example a keyed hash) so records can still be "
            "linked by whoever holds the key, which means the data remain personal data.\n"
            "- *Anonymisation* removes or generalises identifiers so that no one can be re-identified, even with extra "
            "information, and the key is destroyed or never kept.")
update_section(REPORT, "privacy", "### (ii) Privacy: classification of every column and key\n\n" + priv_txt, TITLE)

# ------------------------------------------------------------------ (iv) human oversight bands from the cost sweep
Xtr, ytr = train.drop(columns=["cancelled"]), train["cancelled"].to_numpy()
oof = cross_val_predict(clone(cancel), Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
cost = np.array([(FN_COST * ((oof < t) & (ytr == 1)).sum() + FP_COST * ((oof >= t) & (ytr == 0)).sum()) / len(ytr) * 1000 for t in grid])
prec = np.array([ytr[oof >= t].mean() if (oof >= t).any() else 0 for t in grid])
t_cost = float(grid[int(np.argmin(cost))])
MIN_PREC = 0.40
ok = [t for t, pr in zip(grid, prec) if t >= T and pr >= MIN_PREC]
t_hi = float(ok[0]) if ok else float(grid[-1])
print(f"cost-optimal threshold on OOF {t_cost} (saved {T}); human-call threshold (OOF precision >= {MIN_PREC}) {t_hi}")
band = np.where(p >= t_hi, 2, np.where(p >= T, 1, 0))
names = ["Low risk", "Medium risk", "High risk"]
rule = [f"p < {T}", f"{T} <= p < {t_hi}", f"p >= {t_hi}"]
action = ["no action", "proactive confirmation message", "human support call"]
orr = []
for b in range(3):
    m = band == b
    orr.append({"band": names[b], "rule": rule[b], "action": action[b], "orders per 1,000": 1000 * m.mean(),
                "actual cancellations per 1,000 orders": 1000 * ((y == 1) & m).sum() / len(y),
                "share of band that cancels": y[m].mean() if m.any() else np.nan,
                "cost per 1,000 orders (INR)": (FN_COST * ((y == 1) & m).sum() if b == 0 else FP_COST * ((y == 0) & m).sum()) / len(y) * 1000})
odf = pd.DataFrame(orr)
over_txt = (f"Bands come from the Stage 2 cost sweep (out-of-fold training predictions, thresholds 0.05-0.95). The lower "
            f"boundary is the saved cost-optimal threshold **{T}**. The upper boundary **{t_hi}** is the lowest threshold above it at "
            f"which at least {MIN_PREC:.0%} of flagged out-of-fold orders really cancel - a human call is only worth a person's "
            "time when it is right at least two times in five (a design choice; change it if support capacity differs). "
            "Volumes and cancellation shares are measured on the test set.\n\n" + md_table(odf) +
            f"\n\nCost column: for *Low risk* the cost is the INR {FN_COST} per missed cancellation; for the two flagged bands it is the "
            f"INR {FP_COST} per unnecessary contact (the brief's cost model, where a caught cancellation costs nothing). The brief "
            "gives no separate price for a human call versus an automated message, so none is invented here: the number of human "
            "calls per 1,000 orders in the *High risk* row is the staffing figure for operations. Humans also review any "
            "customer complaint about a wrongly flagged order.")
update_section(REPORT, "oversight", "### (iv) Human oversight policy\n\n" + over_txt, TITLE)
print(odf.round(3).to_string(index=False))

# ------------------------------------------------------------------ (iii) model cards and decision records
log = pd.read_csv("experiments/experiment_log.csv")
final = log[log.run_id == "FINAL"].iloc[0]
pred_eta = eta.predict(test)
res = test["delivery_time_min"].to_numpy() - pred_eta
eta_seg = pd.DataFrame([{"city": c, "orders": int((test.city == c).sum()),
                         "RMSE (min)": float(np.sqrt(mean_squared_error(test.delivery_time_min[test.city == c], pred_eta[(test.city == c).to_numpy()]))),
                         "MAE (min)": float(mean_absolute_error(test.delivery_time_min[test.city == c], pred_eta[(test.city == c).to_numpy()]))}
                        for c in CITIES])
base_rmse = float(np.sqrt(mean_squared_error(test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean()))))
eta_model = type(eta.steps[-1][1]).__name__
cancel_model = type(cancel.steps[-1][1]).__name__
pay_rate = pd.Series(flag).groupby(test["payment_mode"].to_numpy()).mean()
cod_txt = (f"In the test set the model flags {100 * pay_rate['cod']:.1f}% of cash-on-delivery orders versus "
           f"{100 * pay_rate.drop('cod').mean():.1f}% of the other payment modes on average, so cash-on-delivery customers are contacted more often.")
bands = pd.cut(test["distance_km"], [0, 3, 6, np.inf], labels=["short (0-3 km]", "medium (3-6 km]", "long (>6 km)"])
band_std = pd.Series(res).groupby(bands.to_numpy(), observed=True).std(ddof=1).reindex(["short (0-3 km]", "medium (3-6 km]", "long (>6 km)"])
band_txt = ("residual standard deviation by distance band: " + ", ".join(f"{k} {v:.2f} min" for k, v in band_std.items()) +
            (" - the spread widens with distance." if band_std.is_monotonic_increasing else " - the spread does not widen steadily with distance."))
pr_auc = float(average_precision_score(y, p))
tp, fp, fn = int(((flag == 1) & (y == 1)).sum()), int(((flag == 1) & (y == 0)).sum()), int(((flag == 0) & (y == 1)).sum())
cost_test = (FN_COST * fn + FP_COST * fp) / len(y) * 1000
cost0 = FN_COST * y.sum() / len(y) * 1000
eta_card = f"""# Model card - ETA (delivery-time) regression

**Model:** {eta_model} inside a scikit-learn pipeline (`models/eta_pipeline.joblib`); first step `src.features.build_features`.
**Version string in the API:** `eta-<first 8 hex of the file SHA-256>`.

## Intended use
Show a customer an estimated delivery time at order time. Not for staff performance management, pay or penalties, and not
for orders outside the five cities (Bengaluru, Mumbai, Delhi, Hyderabad, Pune) or the January-April 2026 operating pattern.

## Training data
Synthetic orders generated by `data/generate_data.py` (seed 2026), cleaned in Part A: {len(train)} training and {len(test)} test
orders. Features known at order time: distance, rider load, weather, hour of day (cyclical), peak flag, restaurant attributes
(typical prep time, rating, price tier, frequency), city, payment mode, items, order value, promo flag, plus an
interaction (distance x rain) and a distance band. `prep_time_min` (realised kitchen time) is excluded because it is not known
when the estimate is shown (see `docs/decisions.md`).

## Metrics (test set, evaluated once)
| metric | value |
|---|---|
| RMSE | {final.test_rmse:.4f} min |
| MAE | {final.test_mae:.4f} min |
| R-squared | {final.test_r2:.4f} |
| baseline RMSE (training mean) | {base_rmse:.4f} min |
| reduction vs baseline | {100 * (1 - final.test_rmse / base_rmse):.1f}% |
| residual mean / std | {res.mean():.3f} / {res.std(ddof=1):.3f} min |

By city:

{md_table(eta_seg)}

## Limitations
The data are synthetic, so real traffic, restaurant delays and festival demand are not represented. On the test set, {band_txt}
The estimate is least reliable where that spread is largest and for the {int(test.distance_km.isna().sum())} test orders
with missing distance, where the pipeline falls back to an imputed median. The model assumes today's relationships hold;
see the drift checks in `reports/partE_serving_and_responsible_ai.md`.

## Ethical considerations
A too-optimistic estimate misleads customers and a too-pessimistic one loses orders; the estimate should be shown as a range
or with a margin, not as a promise. Rider-facing use would need a separate fairness review because load and distance can
disadvantage riders in some areas. No personal identifiers are used as features or written to logs.
"""
cancel_card = f"""# Model card - cancellation-risk classifier

**Model:** {cancel_model} inside a scikit-learn pipeline (`models/cancel_pipeline.joblib`), chosen by mean cross-validated
precision-recall AUC (see `reports/partB_cancel_risk.md`). **Decision threshold:** {T} (`models/cancel_threshold.json`), chosen
on training out-of-fold predictions by business cost.

## Intended use
Flag orders at order time that are likely to be cancelled so operations can send a confirmation message or call. A flag is a
prompt for a low-cost check, never a reason to refuse service, penalise a customer or restrict payment options.

## Training data
{len(train)} training orders, {int(ytr.sum())} cancelled ({100 * ytr.mean():.2f}%), synthetic. Leak-free features only: `refund_issued` and
`delivery_time_min` are excluded (they exist only after the outcome), as are identifiers and `prep_time_min`.

## Metrics (test set)
| metric | value |
|---|---|
| precision-recall AUC | {pr_auc:.4f} (no-skill {y.mean():.4f}) |
| recall at threshold {T} | {tp / (tp + fn):.4f} |
| precision at threshold {T} | {tp / (tp + fp):.4f} |
| expected cost per 1,000 orders | INR {cost_test:.0f} (flagging nothing: INR {cost0:.0f}) |

By city (selection rate, true-positive rate, false-positive rate, precision):

{md_table(fdf)}

Fairness summary: demographic parity difference {dpd:.4f}, equal-opportunity difference {eod:.4f}, selection ratio {ratio:.4f}.

## Limitations
Only about {int(y.sum())} cancellations exist in the test set, so every segment figure is noisy; precision is low (roughly {100 * tp / (tp + fp):.0f}%),
so most flagged orders would have been completed - which is why the action must be cheap. Class-weighting makes the raw
probability uncalibrated: use it for ranking and for the stored threshold, not as a literal chance of cancellation. The
synthetic data lack real fraud, payment-failure and restaurant-side causes of cancellation.

## Ethical considerations
Flags must not be used to discriminate by city, payment mode or promo use. {cod_txt}
Customers who are wrongly contacted bear a small cost, so the action bands in `reports/partE_serving_and_responsible_ai.md`
reserve human calls for the highest-risk orders. Predictions are logged without identifiers, and the model should be
re-checked for drift and by-city fairness before every release.
"""
open("docs/model_card_eta.md", "w", encoding="utf-8").write(eta_card)
open("docs/model_card_cancel_risk.md", "w", encoding="utf-8").write(cancel_card)

dec = f"""# Decision records and risk register

## DR-1: Exclude `prep_time_min` from the models
- **Context:** `prep_time_min` is the realised kitchen time. At the moment the estimate or the cancellation risk is shown the
  food has not been prepared, so the value is not known (and would leak the outcome in a real system).
- **Decision:** exclude it from both pipelines; use the restaurant's typical `avg_prep_min` instead. `rider_load` is kept because
  the dispatch system knows it at order time. `prep_time_min` is still monitored for drift as a data input.
- **Consequence:** a little accuracy is given up (ETA RMSE {final.test_rmse:.2f} min), but offline results describe what production
  can achieve, and the API request does not need a value nobody has.

## DR-2: Serve the {eta_model} ETA model
- **Context:** several model families were compared with the same 5-fold CV and one validation split (`experiments/experiment_log.csv`).
- **Decision:** the model with the lowest mean cross-validated RMSE was chosen before the test set was touched (FINAL row).
- **Consequence:** a simple, fast, easy-to-explain model that beats the baseline by {100 * (1 - final.test_rmse / base_rmse):.1f}%; if the relationship
  becomes non-linear in production, tree models are the first alternative to re-test.

## DR-3: Flag cancellations with a cost-based threshold ({T}), not 0.5
- **Context:** a missed cancellation costs INR {FN_COST}, an unnecessary confirmation INR {FP_COST}; only about 6.5% of orders cancel.
- **Decision:** choose the threshold on training out-of-fold predictions by expected cost and store it in `models/cancel_threshold.json`.
- **Consequence:** test cost INR {cost_test:.0f} per 1,000 orders versus INR {cost0:.0f} for flagging nothing. Precision stays low, so actions are cheap
  and tiered (human calls only for the highest band).

## DR-4: Free local fallbacks for the language model, embeddings and re-ranker
- **Context:** the project must run on free local resources; downloads or memory may be missing.
- **Decision:** every component has a documented fallback (deterministic stub, TF-IDF cosine, row (d) = row (c)) chosen automatically and
  named in the reports.
- **Consequence:** the system always starts, but fallback quality is lower, so reported assistant metrics must always state the backend used.

## DR-5: Log no personal data or request bodies
- **Context:** prediction logs are useful for monitoring but easy to over-collect.
- **Decision:** log only timestamp, model version, endpoint, prediction, confidence and latency.
- **Consequence:** the logs cannot be used to debug a single customer's case; that needs a separate, access-controlled process.

## Risk register
| # | risk | likelihood | impact | mitigation | owner |
|---|---|---|---|---|---|
| R1 | Input drift (distance, weather mix) degrades ETA | medium | high | PSI/KS checks, retraining rule, release gates | ML engineer |
| R2 | Low-precision cancellation flags annoy customers | high | medium | cheap tiered actions, human calls only in the top band | Operations |
| R3 | Differences in flag rates between cities | medium | medium | by-city fairness report each release, per-city thresholds if gaps persist | ML engineer |
| R4 | Prompt injection or data leakage through the assistant | medium | high | two-level input guard, output guard (PII masking, link allow-list), refusals logged | Security |
| R5 | Assistant answers from the wrong policy when retrieval fails | medium | medium | similarity threshold, cited sources, evaluation with component-wise failure table | ML engineer |
| R6 | Unsafe pickle loaded from an untrusted source | low | high | load model files only from this repository; check SHA-256 | Platform |
| R7 | Training-serving skew | low | high | one `build_features` inside both saved pipelines, API-vs-offline equality test | ML engineer |
"""
open("docs/decisions.md", "w", encoding="utf-8").write(dec)
update_section(REPORT, "docs", "### (iii) Documentation\n\n`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and "
               "`docs/decisions.md` (five decision records and a seven-row risk register) were generated by "
               "`scripts/partE_responsible_ai.py` from the saved models and data. Review and edit them in your own words.", TITLE)
print("wrote docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md and report sections")
