# %% [markdown]
# # Stage 2: ML pipeline - H2 composition in biomass steam gasification
# **System:** biomass steam gasification (fixed / fluidized bed).
# **ML task:** regression. Predict H2 in the product gas (mol%) from biomass composition and
# operating conditions (temperature, steam-to-biomass ratio, gasifier type).
# **Data:** Training_dataset_cleaned.xlsx (sheet "Clean_Data", 86 rows, 19 feedstocks, 14 papers).
#
# Run: `python ML_Pipeline_Stage2.py`  (or run cell by cell in VS Code / Jupyter).
# Needs: pandas numpy scikit-learn matplotlib openpyxl joblib scipy
# Outputs are written to the folder `ml_outputs/` (figures, metrics, saved model for Stage 3).

# %% 0. Imports and settings
import os, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
if os.environ.get("SHOW_PLOTS", "1") != "1":
    matplotlib.use("Agg")                       # no pop-up windows (used for automatic runs)
import matplotlib.pyplot as plt
import joblib
from scipy.stats import randint, uniform, loguniform
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.model_selection import (GroupShuffleSplit, ShuffleSplit, GroupKFold, KFold,
                                     RandomizedSearchCV, cross_val_predict)
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
try:
    HERE = Path(__file__).resolve().parent
except NameError:                                # running in an interactive cell
    HERE = Path.cwd()
DATA_PATH = HERE / "Training_dataset_cleaned.xlsx"
OUT = HERE / "ml_outputs"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    if os.environ.get("SHOW_PLOTS", "1") == "1":
        plt.show()
    plt.close(fig)


def metrics(y_true, y_pred):
    return {"R2": r2_score(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "MAE": mean_absolute_error(y_true, y_pred)}


# %% 1. Load data and first look
df = pd.read_excel(DATA_PATH, sheet_name="Clean_Data")
print("Shape:", df.shape)
print("Papers (DOIs):", df["Source_DOI"].nunique(), "| distinct feedstocks:", df["Feedstock_ID"].nunique())
print("\nMissing values per column (inputs are complete; only some outputs are missing):")
print(df.isna().sum()[df.isna().sum() > 0])

TARGET = "H2 (mol%)"
INPUTS = ["C (wt%, dry)", "H (wt%, dry)", "N (wt%, dry)", "S (wt%, dry)", "O (wt%, dry, by difference)",
          "Ash (wt%, dry)", "Moisture (wt%, as received)", "Volatile matter (wt%, dry)",
          "Fixed carbon (wt%, dry)", "Temperature (°C)", "Steam-to-biomass ratio S/B (kg/kg)"]
# CO, CO2, CH4, gas yield and H2 yield are OUTPUTS of the same experiment -> never used as inputs (leakage).

X = df[INPUTS].copy()
X["Fluidized bed (1=yes)"] = (df["Gasifier_type"] == "fluidized bed").astype(int)   # binary encoding
y = df[TARGET].copy()
groups = df["Feedstock_ID"]
short = {c: c.split(" (")[0] for c in X.columns}
short["Steam-to-biomass ratio S/B (kg/kg)"] = "S/B"
short["Fluidized bed (1=yes)"] = "Fluidized"
print("\nTarget statistics (mol%):")
print(y.describe().round(2))

# %% 2. Preprocessing
# 2.1 Missing values -------------------------------------------------------------
# All 12 inputs are complete. A median imputer is still placed inside the pipeline: it is fitted on
# the training data only (no leakage) and protects the web app (Stage 3) against an empty field.
# Median is used instead of mean because several variables are skewed (N, S, Ash).
print("\nMissing values in inputs:", int(X.isna().sum().sum()))

# 2.2 Outliers (IQR rule) ----------------------------------------------------------
q1, q3 = X.quantile(0.25), X.quantile(0.75)
iqr = q3 - q1
mask = (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)
outlier_table = pd.DataFrame({"n_outliers": mask.sum(), "min": X.min(), "max": X.max()}).query("n_outliers > 0")
print("\nIQR outlier check (inputs):")
print(outlier_table.round(2))
# DECISION: keep them. They are real feedstocks / conditions (e.g. N-rich biomass, S/B up to ~3), not
# measurement errors, and with 86 rows deleting them would remove whole feedstocks. Instead the pipeline
# uses RobustScaler (median / IQR) for scale-sensitive models, and tree ensembles are insensitive to outliers.

# 2.3 Multicollinearity ----------------------------------------------------------------
corr = X.rename(columns=short).corr()
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
fig.colorbar(im, label="Pearson r"); ax.set_title("Input correlation matrix")
finish(fig, "01_correlation_matrix.png")
pairs = [(a, b, round(corr.loc[a, b], 2)) for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:]
         if abs(corr.loc[a, b]) > 0.8]
print("\nStrongly correlated input pairs (|r| > 0.8):", pairs)
# C, O, VM, FC are linked because they describe the same biomass (O is calculated by difference; VM+FC+Ash=100).
# DECISION: keep all features (linear models would suffer, tree ensembles tolerate this) and judge feature
# influence with permutation importance later, not with raw coefficients.

# 2.4 Two evaluation scenarios ----------------------------------------------------------
# Rows from the same biomass are almost identical in composition, so HOW we split decides what we measure:
#   Scenario A (random 80/20 split): the same feedstock can be in train and test -> measures how well the model
#               predicts NEW OPERATING CONDITIONS for biomass it has already seen (interpolation).
#   Scenario B (split by Feedstock_ID): test feedstocks are never seen in training -> measures how well the model
#               predicts a COMPLETELY NEW BIOMASS (what a new user of the Stage 3 app may enter).
# Both are reported. A is optimistic for new feedstocks (leakage); B is the honest test of generalisation.
SCENARIOS = {
    "A: known feedstocks (random split)": dict(
        split=ShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE),
        tune_cv=KFold(5, shuffle=True, random_state=RANDOM_STATE), grouped=False),
    "B: unseen feedstocks (split by feedstock)": dict(
        split=GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE),
        tune_cv=GroupKFold(n_splits=5), grouped=True),
}
for name, sc in SCENARIOS.items():
    tr, te = next(sc["split"].split(X, y, groups))
    sc.update(tr=tr, te=te)
    print(f"{name}: train {len(tr)} rows / {groups.iloc[tr].nunique()} feedstocks | "
          f"test {len(te)} rows / {groups.iloc[te].nunique()} feedstocks "
          f"({len(set(groups.iloc[te]) & set(groups.iloc[tr]))} shared with training)")

# 2.5 Evidence that the two scenarios differ ---------------------------------------------
rf_check = RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE)
p_rand = cross_val_predict(rf_check, X, y, cv=KFold(5, shuffle=True, random_state=1))
p_grp = cross_val_predict(rf_check, X, y, cv=GroupKFold(5), groups=groups)
print("\nRandom Forest, 5-fold CV on all data:")
print(f"  random split        R2 = {r2_score(y, p_rand):.2f}   RMSE = {mean_squared_error(y, p_rand) ** .5:.2f} mol%")
print(f"  split by feedstock  R2 = {r2_score(y, p_grp):.2f}   RMSE = {mean_squared_error(y, p_grp) ** .5:.2f} mol%")
print("  -> accuracy drops a lot for unseen feedstocks: the random split partly rewards memorising a feedstock.")


# 2.6 Why is accuracy on a new feedstock limited? Where does the variation in H2 come from? -------
def share_explained(col):                         # share of H2 variance explained by group means alone
    m = y.groupby(df[col]).transform("mean")
    return 1 - ((y - m) ** 2).sum() / ((y - y.mean()) ** 2).sum()
print("\nShare of the H2 variance explained by the group label alone:")
for col in ["Source_DOI", "Feedstock_ID", "Gasifier_type"]:
    print(f"  {col:14s}: {share_explained(col) * 100:3.0f}%  ({df[col].nunique()} groups)")
print(df.groupby("Gasifier_type")[TARGET].agg(["count", "mean", "std"]).round(1))
# Trend INSIDE one feedstock (same biomass, only temperature changes) is much cleaner than the pooled trend:
slopes = []
for fid, g in df.groupby("Feedstock_ID"):
    if g["Temperature (°C)"].nunique() >= 3 and g["Steam-to-biomass ratio S/B (kg/kg)"].nunique() <= 2:
        slopes.append(np.polyfit(g["Temperature (°C)"], g[TARGET], 1)[0] * 100)
print(f"Within-feedstock H2 vs temperature: {len(slopes)} series, slope positive in {sum(s > 0 for s in slopes)} of them "
      f"(median {np.median(slopes):+.1f} mol% per 100 °C); pooled correlation only "
      f"{np.corrcoef(df['Temperature (°C)'], y)[0, 1]:.2f}.")
print("-> Paper / feedstock identity explains about half of the variance (different set-ups, bases, catalysts), so the "
      "model cannot do much better on a new biomass with these columns. This is a data limitation, not a coding error.")

# %% 3. Model development: candidates and baseline
def make_models():
    imp = lambda: SimpleImputer(strategy="median")
    return {
        "Ridge":            make_pipeline(imp(), RobustScaler(), Ridge(alpha=10)),
        "SVR (RBF)":        make_pipeline(imp(), RobustScaler(), SVR(C=20, epsilon=1)),
        "Random Forest":    make_pipeline(imp(), RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)),
        "Extra Trees":      make_pipeline(imp(), ExtraTreesRegressor(n_estimators=200, random_state=RANDOM_STATE)),
        "Gradient Boosting": make_pipeline(imp(), GradientBoostingRegressor(random_state=RANDOM_STATE)),
    }
# Why these candidates: Ridge = linear reference (is the problem linear?); SVR = smooth non-linear;
# tree ensembles = capture interactions such as T x S/B, need no scaling, give feature importance.

PARAM_SPACES = {                                  # search spaces for the families that can be tuned below
    "Random Forest": {"randomforestregressor__n_estimators": randint(100, 300),
                      "randomforestregressor__max_depth": [3, 5, 8, 12, None],
                      "randomforestregressor__min_samples_leaf": randint(1, 8),
                      "randomforestregressor__max_features": [0.4, 0.6, 0.8, 1.0]},
    "Extra Trees":   {"extratreesregressor__n_estimators": randint(100, 300),
                      "extratreesregressor__max_depth": [3, 5, 8, 12, None],
                      "extratreesregressor__min_samples_leaf": randint(1, 8),
                      "extratreesregressor__max_features": [0.4, 0.6, 0.8, 1.0]},
    "Gradient Boosting": {"gradientboostingregressor__n_estimators": randint(50, 300),
                          "gradientboostingregressor__learning_rate": loguniform(0.01, 0.3),
                          "gradientboostingregressor__max_depth": randint(1, 4),
                          "gradientboostingregressor__subsample": uniform(0.5, 0.5),
                          "gradientboostingregressor__min_samples_leaf": randint(1, 8),
                          "gradientboostingregressor__max_features": [0.5, 0.7, 1.0]},
}
models = make_models()
results, fitted = {}, {}

for sname, sc in SCENARIOS.items():
    tr, te, grouped = sc["tr"], sc["te"], sc["grouped"]
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    gtr = groups.iloc[tr] if grouped else None
    print("\n" + "=" * 78 + f"\nSCENARIO {sname}\n" + "=" * 78)

    # candidates, default settings, cross-validated on the TRAINING part only
    rows = []
    for mname, model in models.items():
        p = cross_val_predict(model, Xtr, ytr, cv=sc["tune_cv"], groups=gtr)
        rows.append({"Model": mname, **metrics(ytr, p)})
    cand = pd.DataFrame(rows).set_index("Model").sort_values("RMSE")
    print("Candidate models (defaults), 5-fold CV on the training set:")
    print(cand.round(3))
    base_name = next(n for n in cand.index if n in PARAM_SPACES)      # best tunable family by CV RMSE
    print(f"BASELINE = {base_name} with default hyperparameters (lowest CV RMSE among the tunable non-linear models;")
    print("           handles T x S/B interaction, needs no scaling, suits small tabular data).")
    baseline = clone(models[base_name]).fit(Xtr, ytr)

    # %% 4. Model optimisation: randomised hyperparameter search with the same CV scheme
    search = RandomizedSearchCV(clone(models[base_name]), PARAM_SPACES[base_name], n_iter=30,
                                cv=sc["tune_cv"], scoring="neg_root_mean_squared_error",
                                random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(Xtr, ytr, groups=gtr)
    tuned = search.best_estimator_
    print("Best hyperparameters:", {k.split("__")[1]: (round(v, 4) if isinstance(v, float) else v)
                                    for k, v in search.best_params_.items()})
    print(f"Cross-validated RMSE on training data: baseline {cand.loc[base_name, 'RMSE']:.2f} -> tuned {-search.best_score_:.2f} mol%")

    pb, pt = baseline.predict(Xte), tuned.predict(Xte)
    results[sname] = {"family": base_name, "Baseline": metrics(yte, pb), "Optimised": metrics(yte, pt),
                      "yte": yte, "pb": pb, "pt": pt}
    fitted[sname] = (baseline, tuned, Xte, yte)

# %% 5. Evaluation: baseline vs optimised
summary = []
for sname, r in results.items():
    for kind in ("Baseline", "Optimised"):
        summary.append({"Scenario": sname[:1], "Model": f"{kind} ({r['family']})", **r[kind],
                        "RMSE % of mean H2": r[kind]["RMSE"] / y.mean() * 100})
summary = pd.DataFrame(summary).set_index(["Scenario", "Model"])
print("\n=== Baseline vs optimised on the TEST sets ===")
print(summary.round(3))
print(f"\nStd of H2 in the data = {y.std():.1f} mol%. A model that always predicts the mean has R2 = 0 and RMSE = {y.std():.1f}.")
for sname, r in results.items():
    m = r["Optimised"]
    print(f"\n[{sname[:1]}] optimised: RMSE = {m['RMSE']:.1f} mol% (~{m['RMSE'] / y.mean() * 100:.0f}% of the mean H2 of {y.mean():.0f} mol%), "
          f"MAE = {m['MAE']:.1f} mol%, R2 = {m['R2']:.2f}")
print("\nMeaning: RMSE = typical error of the predicted H2 content of the gas (penalises large misses); "
      "MAE = average absolute miss; R2 = share of the H2 variance explained (0 = no better than the mean).")

fig, axes = plt.subplots(2, 3, figsize=(13, 8))
lims = [0, y.max() + 5]
for row, (sname, r) in enumerate(results.items()):
    for col, (pred, title) in enumerate([(r["pb"], "Baseline"), (r["pt"], "Optimised")]):
        ax = axes[row, col]
        ax.scatter(r["yte"], pred, c="#2A9D9B", edgecolor="k", s=36)
        ax.plot(lims, lims, "k--", lw=1); ax.set_xlim(lims); ax.set_ylim(lims)
        mm = metrics(r["yte"], pred)
        ax.set_title(f"{sname[:1]} - {title} ({r['family']})\nR2={mm['R2']:.2f}, RMSE={mm['RMSE']:.1f}")
        ax.set_xlabel("Measured H2 (mol%)"); ax.set_ylabel("Predicted H2 (mol%)")
    ax = axes[row, 2]
    ax.scatter(r["pt"], r["yte"] - r["pt"], c="#B8893A", edgecolor="k", s=36); ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_title(f"{sname[:1]} - Optimised residuals"); ax.set_xlabel("Predicted H2 (mol%)"); ax.set_ylabel("Measured - predicted")
finish(fig, "02_parity_and_residuals.png")

# %% 6. Engineering interpretation: which inputs matter and do the trends make chemical sense?
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (sname, (baseline, tuned, Xte, yte)) in zip(axes, fitted.items()):
    perm = permutation_importance(tuned, Xte, yte, n_repeats=30, random_state=RANDOM_STATE, scoring="r2")
    imp = pd.Series(perm.importances_mean, index=[short[c] for c in X.columns]).sort_values()
    ax.barh(imp.index, imp.values, color="#2A9D9B")
    ax.set_title(f"Permutation importance - scenario {sname[:1]}"); ax.set_xlabel("Drop in R2 when the feature is shuffled")
    print(f"\nPermutation importance, scenario {sname[:1]} (largest first):")
    print(imp.sort_values(ascending=False).round(3).head(6))
finish(fig, "03_permutation_importance.png")
print("\nCaution: gasifier type is partly confounded with the source paper (fixed-bed and fluidized-bed data come from "
      "different groups, feedstocks and set-ups), so its importance is not purely a reactor-physics effect.")

# One-factor sensitivity: vary one operating condition, hold everything else at the median feedstock.
tuned_B = fitted[list(fitted)[1]][1]
tuned_A = fitted[list(fitted)[0]][1]
base_row = X.median().to_frame().T
base_row["Fluidized bed (1=yes)"] = 1
T_col, SB_col = "Temperature (°C)", "Steam-to-biomass ratio S/B (kg/kg)"
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
trend = {}
for ax, col, grid, lab in [(axes[0], T_col, np.linspace(X[T_col].min(), X[T_col].max(), 40), "Temperature (°C)"),
                           (axes[1], SB_col, np.linspace(X[SB_col].min(), min(X[SB_col].max(), 2.5), 40), "Steam-to-biomass ratio (kg/kg)")]:
    sweep = pd.concat([base_row] * len(grid), ignore_index=True); sweep[col] = grid
    ax.plot(grid, tuned_A.predict(sweep), color="#B8893A", lw=2, label="Optimised, scenario A")
    ax.plot(grid, tuned_B.predict(sweep), color="#B03A2E", lw=2, label="Optimised, scenario B")
    ax.scatter(X[col], y, s=12, alpha=0.35, color="#2A9D9B", label="Data (all feedstocks)")
    ax.set_xlabel(lab); ax.set_ylabel("H2 (mol%)"); ax.legend(fontsize=8)
    trend[col] = [float(np.polyfit(grid, m.predict(sweep), 1)[0]) for m in (tuned_A, tuned_B)]
axes[0].set_title("Effect of temperature (median feedstock, fluidized)"); axes[1].set_title("Effect of S/B ratio (median feedstock, fluidized)")
finish(fig, "04_sensitivity_trends.png")
print(f"\nModel trend A/B: dH2/dT = {trend[T_col][0] * 100:+.1f} / {trend[T_col][1] * 100:+.1f} mol% per 100 °C, "
      f"dH2/d(S/B) = {trend[SB_col][0]:+.2f} / {trend[SB_col][1]:+.2f} mol% per unit S/B")
print("Check against chemistry: steam reforming and char gasification are endothermic (favoured by higher T); "
      "a higher S/B pushes the water-gas-shift reaction CO + H2O <-> CO2 + H2 towards H2.")

# %% 7. Robustness for the hard case (scenario B): nested cross-validation
# The B test set holds only ~4 feedstocks, so its result is noisy. Nested CV repeats the whole procedure
# (tuning inside each fold) over 5 different groups of unseen feedstocks.
base_B = results[list(results)[1]]["family"]
pb_, pt_ = np.zeros(len(y)), np.zeros(len(y))
for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(X, y, groups), 1):
    bk = clone(models[base_B]).fit(X.iloc[a], y.iloc[a])
    sk = RandomizedSearchCV(clone(models[base_B]), PARAM_SPACES[base_B], n_iter=12, cv=GroupKFold(n_splits=3),
                            scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE, n_jobs=-1)
    sk.fit(X.iloc[a], y.iloc[a], groups=groups.iloc[a])
    pb_[b], pt_[b] = bk.predict(X.iloc[b]), sk.best_estimator_.predict(X.iloc[b])
nested = pd.DataFrame({"Baseline": metrics(y, pb_), "Optimised": metrics(y, pt_)}).T
print(f"\n=== Nested 5-fold CV by feedstock ({base_B}; all 86 rows, pooled predictions) ===")
print(nested.round(3))

# %% 8. Final model for Stage 3 (web app)
# Tuned on ALL rows with CV by feedstock (the conservative choice: it rewards settings that generalise to new
# biomass), then refitted on all 86 rows.
final_search = RandomizedSearchCV(clone(models[base_B]), PARAM_SPACES[base_B], n_iter=30,
                                  cv=GroupKFold(n_splits=5), scoring="neg_root_mean_squared_error",
                                  random_state=RANDOM_STATE, n_jobs=-1)
final_search.fit(X, y, groups=groups)
final_model = final_search.best_estimator_
joblib.dump(final_model, OUT / "h2_model.joblib")
import sklearn
meta = {"sklearn_version": sklearn.__version__, "features": list(X.columns), "target": TARGET, "model": base_B,
        "best_params": {k.split("__")[1]: (float(v) if isinstance(v, (float, np.floating)) else v)
                        for k, v in final_search.best_params_.items()},
        "input_ranges_min_max_median": {c: [float(X[c].min()), float(X[c].max()), float(X[c].median())] for c in X.columns},
        "nested_cv_unseen_feedstocks": nested.loc["Optimised"].to_dict()}
json.dump(meta, open(OUT / "model_metadata.json", "w"), indent=2, default=float)
summary.to_csv(OUT / "metrics_summary.csv")
print(f"\nSaved to {OUT}: h2_model.joblib, model_metadata.json, metrics_summary.csv and 4 figures.")

# %% 9. Summary to read out
print("\n================ SUMMARY ================")
print(summary.round(2))
print(f"Nested CV, unseen feedstocks: baseline R2 {nested.loc['Baseline', 'R2']:.2f}, RMSE {nested.loc['Baseline', 'RMSE']:.1f}  |  "
      f"optimised R2 {nested.loc['Optimised', 'R2']:.2f}, RMSE {nested.loc['Optimised', 'RMSE']:.1f} mol%")
print("Limitation: only 19 feedstocks and no catalyst / sorbent / bed-material / pressure columns, so accuracy on a "
      "completely new biomass is limited; predictions are most reliable inside the training ranges of T and S/B.")
