"""Part A: data foundation and statistical audit.
Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
Reads data/orders.csv, restaurants.csv, customers.csv.
Writes data/train.csv, test.csv, train_imputed.csv, test_imputed.csv and reports/partA_data_audit.md.
Every statistic below is learned from the TRAINING set only (the test set is only transformed).
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (CITIES, TS_MAX, TS_MIN, assert_clean, clean_orders, flag_outliers,
                          impute_train_test, load_raw, missing_cells)
from src.report_utils import md_table

SEED = 42
ALPHA = 0.05
np.random.seed(SEED)
R = []  # report lines


def h(title, level=2):
    R.append(f"\n{'#' * level} {title}\n")


def para(text):
    R.append(text + "\n")


# =============================================================== task 2: cleaning
raw = load_raw()
log = []
clean = clean_orders(raw, log)
log_df = pd.DataFrame(log)

# =============================================================== task 3: assertions
assert_clean(clean)
print(f"All Part A cleaning assertions passed. Cleaned row count: {len(clean)}")

# =============================================================== task 4: split, then outliers, then imputation
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
train, test, fences = flag_outliers(train, test)  # fences from TRAIN only
fmt = "%Y-%m-%d %H:%M"
train.to_csv("data/train.csv", index=False, date_format=fmt)  # keeps missing values
test.to_csv("data/test.csv", index=False, date_format=fmt)
train_imp, test_imp, fills = impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False, date_format=fmt)
test_imp.to_csv("data/test_imputed.csv", index=False, date_format=fmt)
log_df.loc[len(log_df)] = ["5. flag value outliers (rows kept)", len(clean), missing_cells(clean)]
log_df.loc[len(log_df)] = ["6. impute train/test (train medians + mode)", len(train_imp) + len(test_imp),
                           missing_cells(train_imp) + missing_cells(test_imp)]
print(f"train {train.shape}, test {test.shape}; outliers flagged: train={train.is_value_outlier.sum()}, "
      f"test={test.is_value_outlier.sum()}")

# =============================================================== task 5: merge + pandas tables (imputed train)
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv")
m = train_imp.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
assert (m["_merge_restaurant"] != "left_only").all(), "orders without restaurant"
m = m.merge(cust.drop(columns=["city"]), on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_customer"] != "left_only").all(), "orders without customer"

tab_a = (m.groupby(["city", "weather"])
         .agg(mean_delivery_min=("delivery_time_min", "mean"), orders=("order_id", "count"),
              cancel_rate=("cancelled", "mean")).reset_index())
m["over60"] = (m["delivery_time_min"] > 60).astype(int)
tab_b = (m.groupby("city")["over60"].mean() * 100).rename("pct_over_60_min")

# =============================================================== task 6: NumPy version, no row loops
y = m["delivery_time_min"].to_numpy(dtype=float)
city_arr = m["city"].astype(str).to_numpy()
weather_arr = m["weather"].astype(str).to_numpy()
cities = np.unique(city_arr)
weathers = np.unique(weather_arr)
cmask = city_arr[:, None] == cities[None, :]                      # n x 5
pct_np = ((cmask & (y > 60)[:, None]).sum(axis=0) / cmask.sum(axis=0)) * 100
M = cmask[:, :, None] & (weather_arr[:, None] == weathers[None, :])[:, None, :]  # n x 5 x 3
mean_np = (M * y[:, None, None]).sum(axis=0) / M.sum(axis=0)       # 5 x 3
pivot = m.pivot_table(index="city", columns="weather", values="delivery_time_min", aggfunc="mean")
diff_pct = np.abs(pct_np - tab_b.reindex(cities).to_numpy()).max()
diff_mat = np.abs(mean_np - pivot.reindex(index=cities, columns=weathers).to_numpy()).max()
assert diff_pct < 1e-6 and diff_mat < 1e-6
print(f"NumPy vs pandas max abs difference: per-city % = {diff_pct:.2e}, 5x3 matrix = {diff_mat:.2e}")

# =============================================================== EDA (train only)
skew_df = pd.DataFrame({
    "variable": ["delivery_time_min", "order_value_inr"],
    "skew_raw": [stats.skew(train_imp["delivery_time_min"]), stats.skew(train_imp["order_value_inr"])],
    "skew_after_log1p": [stats.skew(np.log1p(train_imp["delivery_time_min"])),
                         stats.skew(np.log1p(train_imp["order_value_inr"]))],
})
skip = {"order_id", "customer_id", "restaurant_id", "delivery_time_min", "cancelled", "refund_issued",
        "over60", "is_value_outlier"}
num_cols = [c for c in m.select_dtypes(include="number").columns if c not in skip]
corr = m[num_cols].corrwith(m["delivery_time_min"]).sort_values(key=np.abs, ascending=False)
top3 = corr.head(3).rename("pearson_r").reset_index().rename(columns={"index": "feature"})

# data-quality table (counts on the raw file after removing duplicates, so they are per distinct row)
r1 = raw.drop_duplicates()
n_items0 = int((r1["items"] == 0).sum())
n_dist_neg = int((r1["distance_km"] < 0).sum())
n_missing_pre = missing_cells(r1)
n_na_text = int((r1["weather"] == "NA").sum())
n_dayfirst = int((~r1["order_ts"].astype(str).str.match(r"^\d{4}-")).sum())
n_city_var = int((~r1["city"].isin(CITIES)).sum())
n_text_val = int(r1["order_value_inr"].astype(str).str.startswith("INR").sum())
n_ts_bad = int(((clean["order_ts"] < TS_MIN) | (clean["order_ts"] > TS_MAX)
                | (clean["order_ts"] > pd.Timestamp.now())).sum())
dq = pd.DataFrame([
    ["accuracy", f"impossible values: items = 0 ({n_items0} rows) and distance_km < 0 ({n_dist_neg} rows)",
     n_items0 + n_dist_neg, "step 4"],
    ["completeness", f"missing cells in distance_km/prep_time_min/rider_load ({n_missing_pre}) "
                     f"plus the text 'NA' in weather ({n_na_text})", n_missing_pre + n_na_text,
     "step 2 (text NA -> missing); remaining gaps imputed on train only (task 4b)"],
    ["consistency", f"day-first dates ({n_dayfirst}), city case/spacing/'Bangalore' ({n_city_var}), "
                    f"order_value_inr stored as text ({n_text_val})", n_dayfirst + n_city_var + n_text_val,
     "steps 2 and 3"],
    ["timeliness", "timestamps outside 2026-01-01..2026-04-30 or in the future: none found", n_ts_bad,
     "no fix needed (asserted)"],
], columns=["dimension", "defect found", "affected rows", "fixed by"])

# =============================================================== task 8: hypothesis tests (imputed train)
d = train_imp
clear = d.loc[d.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain = d.loc[d.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)

# --------------------------- Test 1: clear vs rain ---------------------------
sw_c, sw_c_p = stats.shapiro(clear)
sw_r, sw_r_p = stats.shapiro(rain)
both_normal = (sw_c_p >= ALPHA) and (sw_r_p >= ALPHA)

full_clear = d.loc[d.weather == "clear", "delivery_time_min"]
full_rain = d.loc[d.weather == "rain", "delivery_time_min"]

if both_normal:
    t1_name = "independent two-sample t-test (Welch)"
    t1_stat, t1_p = stats.ttest_ind(
        full_clear, full_rain, equal_var=False
    )
    t1_h0 = "The mean delivery time is equal in clear and rain weather."
    t1_h1 = "The mean delivery time differs between clear and rain weather."
else:
    t1_name = "Mann-Whitney U test"
    t1_stat, t1_p = stats.mannwhitneyu(
        full_clear, full_rain, alternative="two-sided"
    )
    t1_h0 = "The delivery-time distributions are the same in clear and rain weather."
    t1_h1 = "The delivery-time distributions differ between clear and rain weather."


# --------------------------- Test 2: five cities -----------------------------
city_groups = {
    city: group["delivery_time_min"].dropna()
    for city, group in d.groupby("city")
}

# Check normality separately for each city (random sample of up to 500).
city_normality = {}

for city, values in city_groups.items():
    sample = values.sample(
        n=min(500, len(values)),
        random_state=SEED
    )
    w_stat, p_value = stats.shapiro(sample)
    city_normality[city] = {
        "W": w_stat,
        "p": p_value
    }

all_cities_normal = all(
    result["p"] >= ALPHA
    for result in city_normality.values()
)

groups = [values.to_numpy() for values in city_groups.values()]

if all_cities_normal:
    t2_name = "one-way ANOVA"
    t2_stat, t2_p = stats.f_oneway(*groups)
    t2_h0 = "The mean delivery time is equal across all five cities."
    t2_h1 = "At least one city's mean delivery time differs."
else:
    t2_name = "Kruskal-Wallis H test"
    t2_stat, t2_p = stats.kruskal(*groups)
    t2_h0 = "The delivery-time distributions are the same across all five cities."
    t2_h1 = "At least one city's delivery-time distribution differs."


# --------------------------- Test 3: chi-square ------------------------------
obs = pd.crosstab(d["payment_mode"], d["cancelled"])
chi2, chi_p, dof, exp = stats.chi2_contingency(obs)
exp_df = pd.DataFrame(exp, index=obs.index, columns=obs.columns)


# --------------------------- Test 4: confidence interval ---------------------
x = d["delivery_time_min"].dropna()
mean, sd, n = x.mean(), x.std(ddof=1), len(x)
half = 1.96 * sd / np.sqrt(n)


def decide(p, sig, nosig):
    return sig if p < ALPHA else nosig


# =============================================================== write report
R.append("# Part A - Data foundation and statistical audit\n")
para("All numbers below are produced by `scripts/partA_clean_and_audit.py`. The split is done before any "
     "statistic is computed; every fence, median, mode, skewness and test statistic is learned from the "
     "**training set only**. The test set is only transformed.")

h("1. Cleaning-step log")
para("Missing cells = total missing across distance_km, prep_time_min, rider_load and weather.")
R.append(md_table(log_df))
para(f"\nCleaned row count: **{len(clean)}**. Rows removed by step 1: {log_df.rows[0] - log_df.rows[1]}; "
     f"missing cells change by {log_df.missing_cells[2] - log_df.missing_cells[1]:+d} in step 2 (text NA) and "
     f"{log_df.missing_cells[4] - log_df.missing_cells[3]:+d} in step 4 (impossible rows removed). "
     "Step 3 changes types only, so counts stay the same.")

h("2. Split, outlier flag and imputation (training statistics only)")
para(f"Stratified on `cancelled`, seed {SEED}: train = {len(train)} rows, test = {len(test)} rows.")
para(f"IQR fences on training `order_value_inr`: Q1 = {fences['q1']:.1f}, Q3 = {fences['q3']:.1f}, "
     f"lower = {fences['lower']:.1f}, upper = {fences['upper']:.1f}.")
R.append(md_table(pd.DataFrame({"set": ["train", "test"], "rows": [len(train), len(test)],
                                "is_value_outlier = 1": [int(train.is_value_outlier.sum()),
                                                         int(test.is_value_outlier.sum())]})))
para("\nFlagged rows are kept (not removed or capped): the extreme baskets are needed in Part C.")
R.append(md_table(pd.DataFrame({"column": list(fills), "train fill value": [str(v) for v in fills.values()],
                                "statistic": ["median"] * 3 + ["mode"]})))
para("\nAfter imputation both sets have zero missing values (asserted). `train.csv`/`test.csv` keep their "
     "gaps; the Part B pipelines impute inside cross-validation.")

h("3. Merge and pandas summary tables (imputed training set)")
para("Left joins on restaurant_id (`_merge_restaurant`) and customer_id (`_merge_customer`, customers.city "
     "dropped first); no row is left_only in either indicator (asserted).")
R.append("**(a) Mean delivery time, order count and cancellation rate by city and weather**\n")
R.append(md_table(tab_a))
R.append("\n**(b) Percentage of orders with delivery_time_min above 60, by city**\n")
R.append(md_table(tab_b.reset_index()))

h("4. NumPy re-computation")
para("Boolean masks and axis operations, no row loops. Cities and weather categories are sorted alphabetically.")
R.append("**5 x 3 mean delivery time matrix (rows: city, columns: weather)**\n")
R.append(md_table(pd.DataFrame(mean_np, index=cities, columns=weathers), index=True).replace("| index ", "| city "))
para(f"\nMaximum absolute difference to pandas: per-city percentage = {diff_pct:.2e}, "
     f"5 x 3 matrix = {diff_mat:.2e} (both < 1e-6, asserted).")

h("5. Exploratory analysis (training set)")
R.append("**Skewness before and after log1p**\n")
R.append(md_table(skew_df))
R.append("\n**Three features most correlated with delivery_time_min (Pearson)**\n")
R.append(md_table(top3))
R.append("\n**Data-quality table**\n")
R.append(md_table(dq))

h("6. Hypothesis tests (imputed training set, alpha = 0.05)")

R.append("### Test 1 - clear vs rain weather: delivery time\n")

para(
    f"Normality (Shapiro-Wilk, random sample of 500 each, seed {SEED}): "
    f"clear W = {sw_c:.4f}, p = {sw_c_p:.4g}; "
    f"rain W = {sw_r:.4f}, p = {sw_r_p:.4g}. "
    + (
        "Both samples pass the normality check, so Welch's t-test is used."
        if both_normal else
        "At least one sample departs from normality, so the Mann-Whitney U test is used."
    )
)

para(
    f"- H0: {t1_h0}\n"
    f"- H1: {t1_h1}\n"
    f"- Test: {t1_name} on all clear (n={len(full_clear)}) and "
    f"rain (n={len(full_rain)}) orders; statistic = {t1_stat:.4f}, "
    f"p = {t1_p:.4g}, alpha = {ALPHA}.\n"
    f"- Decision: "
    + decide(
        t1_p,
        "reject H0 - there is statistically significant evidence of a difference "
        "between clear and rainy weather delivery times.",
        "do not reject H0 - there is insufficient evidence of a difference "
        "between clear and rainy weather delivery times."
    )
)

para(
    "This test identifies an association or difference, not causation. "
    "Weather may be a useful ETA predictor, but practical importance should "
    "also be evaluated during model development."
)

para(
    "Type I error: concluding that delivery times differ between clear and "
    "rainy weather when they actually do not (false positive). "
    "Type II error: failing to detect a real difference in delivery times "
    "between clear and rainy weather (false negative)."
)

R.append("### Test 2 - delivery time across the five cities\n")

normality_table = pd.DataFrame([
    {
        "city": city,
        "Shapiro W": result["W"],
        "p-value": f"{result['p']:.3e}",        "normal at 0.05": result["p"] >= ALPHA
    }
    for city, result in city_normality.items()
])

para("Shapiro-Wilk normality checks were performed independently for each city "
     "(random sample of up to 500 observations per city, seed 42).")
R.append(md_table(normality_table) + "\n")

para(
    f"- H0: {t2_h0}\n"
    f"- H1: {t2_h1}\n"
    f"- Test: {t2_name}; statistic = {t2_stat:.4f}, "
    f"p = {t2_p:.4g}, alpha = {ALPHA}.\n"
    f"- Decision: "
    + decide(
        t2_p,
        "reject H0 - there is statistically significant evidence that "
        "at least one city differs. Further analysis is needed to identify "
        "which cities differ.",
        "do not reject H0 - there is insufficient evidence of a difference "
        "across the five cities. This does not prove that city has no effect."
    )
)

R.append("### Test 3 - payment_mode vs cancelled (chi-square test of independence)\n")
para("Observed frequencies (actual counts):\n")
R.append(md_table(obs, index=True))
para("\nExpected frequencies under independence:\n")
R.append(md_table(exp_df, floatfmt="{:.2f}", index=True))

para(
    f"\n- H0: payment mode and cancellation are independent.\n"
    f"- H1: payment mode and cancellation are associated.\n"
    f"- Test: chi-square test of independence, statistic = {chi2:.4f}, "
    f"degrees of freedom = {dof}, p = {chi_p:.4g}, alpha = {ALPHA}.\n"
    f"- Decision: "
      + decide(
    chi_p,
    "reject H0 - there is a statistically significant association "
    "between payment mode and cancellation.",
    "do not reject H0 - there is insufficient evidence of an association "
    "between payment mode and cancellation."
    )
)

para(
    "A significant association does not prove causation. Other factors, "
    "such as order value or delivery distance, may be related to both "
    "payment mode and cancellation."
)

R.append("### Test 4 - 95% confidence interval of mean delivery time\n")
para(
    f"n = {n}, mean = {mean:.3f}, s = {sd:.3f}; "
    f"CI = x-bar +/- 1.96 * s / sqrt(n) = "
    f"**[{mean - half:.3f}, {mean + half:.3f}]** minutes."
)
para(
    "Interpretation: if we repeated the sampling many times, about 95% "
    "of intervals constructed this way would contain the true population "
    "mean. This is not a 95% probability statement about this one interval."
)
h("7. Own analysis (write this section yourself)")
para(
    "TODO: 5-8 sentences in your own words - what defects mattered most, "
    "what surprised you in the tests, and what the data-quality findings "
    "mean for the modelling in Part B."
)

with open("reports/partA_data_audit.md", "w") as f:
    f.write("\n".join(R))

print("Wrote reports/partA_data_audit.md")
