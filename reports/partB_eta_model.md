
# Part B - ETA Prediction Model Development

## 1. Objective

The objective of Part B is to develop a machine learning model that predicts food delivery time (ETA) in minutes using order-level and restaurant-level information.

## 2. Feature Engineering

The feature engineering pipeline includes:

- Restaurant information: cuisine, rating, average preparation time and price tier.
- Order information: number of items and order value.
- Delivery information: distance and rider load.
- Temporal information: order hour, peak-hour indicator and cyclical hour encoding.
- Weather and payment information.
- Restaurant frequency encoding using training data only.
- Distance-weather interaction and distance bands.

### Leakage Prevention

Realised preparation time (`prep_time_min`) was excluded because it is not available when the ETA is initially displayed.

Restaurant average preparation time (`avg_prep_min`) was retained because it represents historical restaurant information.

Frequency encoding and preprocessing were fitted using training data only.

## 3. Model Evaluation Strategy

- Train-validation split: 80:20.
- Random state: 42.
- Cross-validation: 5-fold.
- Cross-validation was conducted on the 80% training partition.
- The 20% validation partition was reserved for final model comparison.
- The final test dataset was not used during model selection.

## 4. Cross-Validation Results

| Model | Best Configuration | CV RMSE | CV SD |
|---|---|---:|---:|
| Lasso | alpha = 0.013895 | 5.4240 | 0.1778 |
| ElasticNet | alpha = 0.000518 | 5.4297 | 0.1809 |
| Ridge | alpha = 1.0 | 5.4299 | 0.1810 |
| Random Forest | depth = 15, leaf = 2 | 5.9442 | 0.1490 |
| KNN | k = 15 | 7.5830 | 0.1844 |

## 5. Validation Results

| Model | RMSE | MAE | R-squared |
|---|---:|---:|---:|
| Lasso | 5.4120 | 4.0690 | 0.8569 |
| ElasticNet | 5.4216 | 4.0755 | 0.8564 |
| Ridge | 5.4225 | 4.0761 | 0.8564 |
| Random Forest | 5.7917 | 4.4154 | 0.8361 |
| KNN | 7.2526 | 5.5434 | 0.7431 |

## 6. Model Selection

Lasso Regression achieved the lowest cross-validation RMSE (5.4240) and the lowest validation RMSE (5.4120).

Its validation MAE was 4.0690 minutes, and its R-squared score was 0.8569.

Therefore, Lasso Regression was selected as the leading candidate model.

Selected hyperparameter:

- Alpha: 0.013894954943731374
- Maximum iterations: 20000

Although Lasso performed best, its improvement over Ridge and ElasticNet was small. The results indicate that regularized linear models performed better than the tested Random Forest and KNN configurations on this dataset.

## 7. Conclusion

The experiments show that regularized linear regression models provide the strongest ETA prediction performance among the five tested approaches.

Lasso is the current leading candidate. Final evaluation on the untouched test dataset will be conducted after the model development and validation stages are complete.
