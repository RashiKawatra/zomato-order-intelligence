# Part B, Stage 1 - Final ETA Evaluation

## Evaluation protocol

- Five-fold cross-validation was performed on the full training dataset.
- The separate 80/20 split was used for validation RMSE, Random Forest OOB comparison and XGBoost early stopping.
- The final selected model was refitted on all training rows.
- Test metrics were calculated once for the selected model.

## kNN cross-validation results

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 8.1991 | 0.2101 |
| 5 | 7.7273 | 0.2344 |
| 7 | 7.5497 | 0.2573 |
| 9 | 7.4716 | 0.2641 |
| 11 | 7.4192 | 0.2566 |
| 13 | 7.3936 | 0.2528 |
| 15 | 7.3886 | 0.2606 |
| 17 | 7.3829 | 0.2529 |
| 19 | 7.4073 | 0.2509 |
| 21 | 7.4274 | 0.2508 |
| 23 | 7.4360 | 0.2600 |
| 25 | 7.4505 | 0.2529 |
| 27 | 7.4541 | 0.2542 |
| 29 | 7.4691 | 0.2530 |
| 31 | 7.4822 | 0.2501 |

## Random Forest comparison


OOB R-squared: **0.8364**

Validation R-squared: **0.8349**

## XGBoost early stopping


Best iteration: **183**

## Final model selection


Selected run: **R10**

Selected model: **lasso**

Parameters: `{"alpha": 0.013894954943731374}`

CV RMSE: **5.4151**

Validation RMSE: **5.4120**

## Final test results


- Test RMSE: **5.5775 minutes**
- Test MAE: **4.1439 minutes**
- Test R-squared: **0.8570**

## Experiment log


The complete experiment log is saved at `experiments/experiment_log.csv`.


Training data SHA-256: `074f6298b4c02ca670deee802549323b2545f3211f28fb55f6262017b5ce29de`

## Saved model


- File: `models/eta_pipeline.joblib`
- Size: 0.004 MB
