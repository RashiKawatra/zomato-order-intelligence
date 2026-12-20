# Decision records and risk register

## DR-1: Exclude `prep_time_min` from the models
- **Context:** `prep_time_min` is the realised kitchen time. At the moment the estimate or the cancellation risk is shown the
  food has not been prepared, so the value is not known (and would leak the outcome in a real system).
- **Decision:** exclude it from both pipelines; use the restaurant's typical `avg_prep_min` instead. `rider_load` is kept because
  the dispatch system knows it at order time. `prep_time_min` is still monitored for drift as a data input.
- **Consequence:** a little accuracy is given up (ETA RMSE 5.58 min), but offline results describe what production
  can achieve, and the API request does not need a value nobody has.

## DR-2: Serve the Lasso ETA model
- **Context:** several model families were compared with the same 5-fold CV and one validation split (`experiments/experiment_log.csv`).
- **Decision:** the model with the lowest mean cross-validated RMSE was chosen before the test set was touched (FINAL row).
- **Consequence:** a simple, fast, easy-to-explain model that beats the baseline by 62.2%; if the relationship
  becomes non-linear in production, tree models are the first alternative to re-test.

## DR-3: Flag cancellations with a cost-based threshold (0.62), not 0.5
- **Context:** a missed cancellation costs INR 120, an unnecessary confirmation INR 15; only about 6.5% of orders cancel.
- **Decision:** choose the threshold on training out-of-fold predictions by expected cost and store it in `models/cancel_threshold.json`.
- **Consequence:** test cost INR 5305 per 1,000 orders versus INR 7876 for flagging nothing. Precision stays low, so actions are cheap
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
