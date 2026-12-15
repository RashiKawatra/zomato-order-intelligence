# Part A - Data foundation and statistical audit

All numbers below are produced by `scripts/partA_clean_and_audit.py`. The split is done before any statistic is computed; every fence, median, mode, skewness and test statistic is learned from the **training set only**. The test set is only transformed.


## 1. Cleaning-step log

Missing cells = total missing across distance_km, prep_time_min, rider_load and weather.

| step | rows | missing_cells |
|---|---|---|
| raw | 12400 | 1245 |
| 1. remove exact duplicates | 12000 | 1200 |
| 2. standardise strings (text NA -> missing) | 12000 | 1440 |
| 3. correct types (value -> float, ts -> datetime) | 12000 | 1440 |
| 4. remove impossible values | 11960 | 1437 |
| 5. flag value outliers (rows kept) | 11960 | 1437 |
| 6. impute train/test (train medians + mode) | 11960 | 0 |

Cleaned row count: **11960**. Rows removed by step 1: 400; missing cells change by +240 in step 2 (text NA) and -3 in step 4 (impossible rows removed). Step 3 changes types only, so counts stay the same.


## 2. Split, outlier flag and imputation (training statistics only)

Stratified on `cancelled`, seed 42: train = 9568 rows, test = 2392 rows.

IQR fences on training `order_value_inr`: Q1 = 404.0, Q3 = 1066.0, lower = -589.0, upper = 2059.0.

| set | rows | is_value_outlier = 1 |
|---|---|---|
| train | 9568 | 124 |
| test | 2392 | 30 |

Flagged rows are kept (not removed or capped): the extreme baskets are needed in Part C.

| column | train fill value | statistic |
|---|---|---|
| distance_km | 3.56 | median |
| prep_time_min | 18.2 | median |
| rider_load | 2.0 | median |
| weather | clear | mode |

After imputation both sets have zero missing values (asserted). `train.csv`/`test.csv` keep their gaps; the Part B pipelines impute inside cross-validation.


## 3. Merge and pandas summary tables (imputed training set)

Left joins on restaurant_id (`_merge_restaurant`) and customer_id (`_merge_customer`, customers.city dropped first); no row is left_only in either indicator (asserted).

**(a) Mean delivery time, order count and cancellation rate by city and weather**

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

**(b) Percentage of orders with delivery_time_min above 60, by city**

| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## 4. NumPy re-computation

Boolean masks and axis operations, no row loops. Cities and weather categories are sorted alphabetically.

**5 x 3 mean delivery time matrix (rows: city, columns: weather)**

| city | clear | heavy_rain | rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

Maximum absolute difference to pandas: per-city percentage = 0.00e+00, 5 x 3 matrix = 1.07e-13 (both < 1e-6, asserted).


## 5. Exploratory analysis (training set)

**Skewness before and after log1p**

| variable | skew_raw | skew_after_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

**Three features most correlated with delivery_time_min (Pearson)**

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

**Data-quality table**

| dimension | defect found | affected rows | fixed by |
|---|---|---|---|
| accuracy | impossible values: items = 0 (25 rows) and distance_km < 0 (15 rows) | 40 | step 4 |
| completeness | missing cells in distance_km/prep_time_min/rider_load (1200) plus the text 'NA' in weather (240) | 1440 | step 2 (text NA -> missing); remaining gaps imputed on train only (task 4b) |
| consistency | day-first dates (2400), city case/spacing/'Bangalore' (1438), order_value_inr stored as text (1200) | 5038 | steps 2 and 3 |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future: none found | 0 | no fix needed (asserted) |

## 6. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1 - clear vs rain weather: delivery time

Normality (Shapiro-Wilk, random sample of 500 each, seed 42): clear W = 0.9658, p = 2.175e-09; rain W = 0.9823, p = 9.232e-06. At least one sample departs from normality, so the Mann-Whitney U test is used.

- H0: The delivery-time distributions are the same in clear and rain weather.
- H1: The delivery-time distributions differ between clear and rain weather.
- Test: Mann-Whitney U test on all clear (n=6759) and rain (n=2053) orders; statistic = 5216525.0000, p = 3.27e-65, alpha = 0.05.
- Decision: reject H0 - there is statistically significant evidence of a difference between clear and rainy weather delivery times.

This test identifies an association or difference, not causation. Weather may be a useful ETA predictor, but practical importance should also be evaluated during model development.

Type I error: concluding that delivery times differ between clear and rainy weather when they actually do not (false positive). Type II error: failing to detect a real difference in delivery times between clear and rainy weather (false negative).

### Test 2 - delivery time across the five cities

Shapiro-Wilk normality checks were performed independently for each city (random sample of up to 500 observations per city, seed 42).

| city | Shapiro W | p-value | normal at 0.05 |
|---|---|---|---|
| Bengaluru | 0.9673 | 4.114e-09 | False |
| Delhi | 0.9724 | 4.151e-08 | False |
| Hyderabad | 0.9827 | 1.174e-05 | False |
| Mumbai | 0.9756 | 2.112e-07 | False |
| Pune | 0.9601 | 2.122e-10 | False |

- H0: The delivery-time distributions are the same across all five cities.
- H1: At least one city's delivery-time distribution differs.
- Test: Kruskal-Wallis H test; statistic = 2.9936, p = 0.5589, alpha = 0.05.
- Decision: do not reject H0 - there is insufficient evidence of a difference across the five cities. This does not prove that city has no effect.

### Test 3 - payment_mode vs cancelled (chi-square test of independence)

Observed frequencies (actual counts):


| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:


| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

- H0: payment mode and cancellation are independent.
- H1: payment mode and cancellation are associated.
- Test: chi-square test of independence, statistic = 182.2249, degrees of freedom = 3, p = 2.917e-39, alpha = 0.05.
- Decision: reject H0 - there is a statistically significant association between payment mode and cancellation.

A significant association does not prove causation. Other factors, such as order value or delivery distance, may be related to both payment mode and cancellation.

### Test 4 - 95% confidence interval of mean delivery time

n = 9568, mean = 53.917, s = 14.557; CI = x-bar +/- 1.96 * s / sqrt(n) = **[53.625, 54.208]** minutes.

Interpretation: if we repeated the sampling many times, about 95% of intervals constructed this way would contain the true population mean. This is not a 95% probability statement about this one interval.


## 7. Own analysis (write this section yourself)

TODO: 5-8 sentences in your own words - what defects mattered most, what surprised you in the tests, and what the data-quality findings mean for the modelling in Part B.
