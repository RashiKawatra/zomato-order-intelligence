# Model card - cancellation-risk classifier

**Model:** XGBClassifier inside a scikit-learn pipeline (`models/cancel_pipeline.joblib`), chosen by mean cross-validated
precision-recall AUC (see `reports/partB_cancel_risk.md`). **Decision threshold:** 0.62 (`models/cancel_threshold.json`), chosen
on training out-of-fold predictions by business cost.

## Intended use
Flag orders at order time that are likely to be cancelled so operations can send a confirmation message or call. A flag is a
prompt for a low-cost check, never a reason to refuse service, penalise a customer or restrict payment options.

## Training data
9568 training orders, 626 cancelled (6.54%), synthetic. Leak-free features only: `refund_issued` and
`delivery_time_min` are excluded (they exist only after the outcome), as are identifiers and `prep_time_min`.

## Metrics (test set)
| metric | value |
|---|---|
| precision-recall AUC | 0.3366 (no-skill 0.0656) |
| recall at threshold 0.62 | 0.5605 |
| precision at threshold 0.62 | 0.2304 |
| expected cost per 1,000 orders | INR 5305 (flagging nothing: INR 7876) |

By city (selection rate, true-positive rate, false-positive rate, precision):

| city | orders | actual cancellations | selection rate | TPR (recall) | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1583 | 0.4848 | 0.1361 | 0.1951 |
| Delhi | 450 | 25 | 0.1378 | 0.6000 | 0.1106 | 0.2419 |
| Hyderabad | 426 | 29 | 0.1549 | 0.6207 | 0.1209 | 0.2727 |
| Mumbai | 525 | 29 | 0.1867 | 0.6552 | 0.1593 | 0.1939 |
| Pune | 473 | 41 | 0.1564 | 0.4878 | 0.1250 | 0.2703 |

Fairness summary: demographic parity difference 0.0489, equal-opportunity difference 0.1703, selection ratio 0.7381.

## Limitations
Only about 157 cancellations exist in the test set, so every segment figure is noisy; precision is low (roughly 23%),
so most flagged orders would have been completed - which is why the action must be cheap. Class-weighting makes the raw
probability uncalibrated: use it for ranking and for the stored threshold, not as a literal chance of cancellation. The
synthetic data lack real fraud, payment-failure and restaurant-side causes of cancellation.

## Ethical considerations
Flags must not be used to discriminate by city, payment mode or promo use. In the test set the model flags 37.3% of cash-on-delivery orders versus 10.4% of the other payment modes on average, so cash-on-delivery customers are contacted more often.
Customers who are wrongly contacted bear a small cost, so the action bands in `reports/partE_serving_and_responsible_ai.md`
reserve human calls for the highest-risk orders. Predictions are logged without identifiers, and the model should be
re-checked for drift and by-city fairness before every release.
