"""
Stage 3 - Hosted web app: H2 content of product gas from biomass steam gasification.
Course: ChE442 Machine Learning for Chemical Engineering (End-to-End ML project).

Run locally:   streamlit run app.py
The app reads the trained model and the figures produced by ML_Pipeline_Stage2.py (folder ml_outputs/).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import streamlit as st

# ------------------------------------------------------------------ edit these two lines
AUTHORS = "Kiran Batool (2023-CH-223) and Amtul Mateen (2023-CH-251)"
COURSE = "ChE442 - Machine Learning for Chemical Engineering | End-to-End ML Project"
# ------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
OUT = APP_DIR / "ml_outputs"
DATA = APP_DIR / "Training_dataset_cleaned.xlsx"
TEAL, GOLD, NAVY, RUST = "#2A9D9B", "#B8893A", "#1B2F45", "#B03A2E"

st.set_page_config(page_title="Biomass Gasification H2 Predictor", page_icon="🌾", layout="wide")
st.markdown(
    f"""<style>
    .banner {{background:{NAVY}; padding:22px 28px; border-radius:14px; margin-bottom:14px;}}
    .banner h1 {{color:white; margin:0; font-size:2.0rem;}}
    .banner p {{color:#E7D9B5; margin:6px 0 0 0; font-size:1.0rem;}}
    .card {{background:#F6F8FA; border-left:6px solid {TEAL}; padding:12px 16px; border-radius:8px; margin:6px 0;}}
    </style>""",
    unsafe_allow_html=True,
)


# =============================================================== loading (cached)
@st.cache_data
def load_data():
    return pd.read_excel(DATA, sheet_name="Clean_Data")


@st.cache_data
def load_meta():
    meta = json.load(open(OUT / "model_metadata.json"))
    metrics = pd.read_csv(OUT / "metrics_summary.csv")
    return meta, metrics


@st.cache_resource
def load_model():
    """Load the saved model; if the library version differs, retrain with the saved best settings."""
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor
    meta, _ = load_meta()
    feats = meta["features"]
    df = load_data()
    X = df[feats[:11]].copy()
    X[feats[11]] = (df["Gasifier_type"] == "fluidized bed").astype(int)
    probe = X.median().to_frame().T[feats]
    import sklearn
    try:
        if meta.get("sklearn_version") != sklearn.__version__:
            raise RuntimeError("scikit-learn version differs from the one that saved the model")
        model = joblib.load(OUT / "h2_model.joblib")
        model.predict(probe)
        return model, "saved model loaded"
    except Exception:
        fam = {"Extra Trees": ExtraTreesRegressor, "Random Forest": RandomForestRegressor,
               "Gradient Boosting": GradientBoostingRegressor}[meta["model"]]
        model = make_pipeline(SimpleImputer(strategy="median"), fam(random_state=42, **meta["best_params"]))
        model.fit(X[feats], df["H2 (mol%)"])
        return model, "model re-trained from the data (library version differed)"


df = load_data()
meta, metrics = load_meta()
model, model_note = load_model()
FEATURES = meta["features"]
RANGES = meta["input_ranges_min_max_median"]          # name -> [min, max, median]
TARGET = meta["target"]
F_C, F_H, F_N, F_S, F_O, F_ASH, F_MOIST, F_VM, F_FC, F_T, F_SB, F_FL = FEATURES
KEYS = {"C": F_C, "H": F_H, "N": F_N, "S": F_S, "Ash": F_ASH, "O": F_O, "Moist": F_MOIST, "VM": F_VM, "FC": F_FC}
y_all = df[TARGET]
mA = metrics[(metrics.Scenario == "A") & metrics.Model.str.startswith("Optimised")].iloc[0]
mB = metrics[(metrics.Scenario == "B") & metrics.Model.str.startswith("Optimised")].iloc[0]
nested = meta["nested_cv_unseen_feedstocks"]
PARAM_TEXT = ", ".join(f"{k} = {'unlimited' if v is None else v}" for k, v in meta["best_params"].items())


# =============================================================== helpers
def predict(rows):
    return model.predict(pd.DataFrame(rows)[FEATURES])


def tree_spread(row):
    """Standard deviation between the individual trees (a measure of model disagreement)."""
    try:
        Xt = model[:-1].transform(pd.DataFrame([row])[FEATURES])
        return float(np.std([t.predict(Xt)[0] for t in model[-1].estimators_]))
    except Exception:
        return None


def share_explained(col):
    m = y_all.groupby(df[col]).transform("mean")
    return 1 - ((y_all - m) ** 2).sum() / ((y_all - y_all.mean()) ** 2).sum()


@st.cache_data
def within_feedstock_slopes():
    t_sl, s_sl = [], []
    for _, g in df.groupby("Feedstock_ID"):
        if g[F_T].nunique() >= 3 and g[F_SB].nunique() <= 2:
            t_sl.append(np.polyfit(g[F_T], g[TARGET], 1)[0] * 100)
        if g[F_SB].nunique() >= 3 and g[F_T].nunique() <= 2:
            s_sl.append(np.polyfit(g[F_SB], g[TARGET], 1)[0])
    return t_sl, s_sl


PRESET_CUSTOM = "Custom / typical biomass (dataset median)"
presets = df.groupby("Feedstock_ID").first()
preset_names = [PRESET_CUSTOM] + [f"{fid} - from {presets.loc[fid, 'Source_DOI']}" for fid in presets.index]


def apply_preset():
    name = st.session_state["preset"]
    if name == PRESET_CUSTOM:
        for k, col in KEYS.items():
            st.session_state[k] = round(float(RANGES[col][2]), 2)
        st.session_state["auto_O"] = st.session_state["auto_FC"] = True
    else:
        row = presets.loc[name.split(" - ")[0]]
        for k, col in KEYS.items():
            st.session_state[k] = round(float(row[col]), 2)
        st.session_state["auto_O"] = st.session_state["auto_FC"] = False    # use the paper's own values


# first run: default values in session state
for k, col in KEYS.items():
    st.session_state.setdefault(k, round(float(RANGES[col][2]), 2))
st.session_state.setdefault("T", 800)
st.session_state.setdefault("SB", 1.1)
st.session_state.setdefault("gtype", "Fluidized bed")
st.session_state.setdefault("auto_O", True)
st.session_state.setdefault("auto_FC", True)

# =============================================================== SIDEBAR: inputs
sb = st.sidebar
sb.header("Process inputs")
sb.selectbox("Start from a feedstock in the data set", preset_names, key="preset", on_change=apply_preset,
             help="Loads the biomass composition reported in a paper. You can edit any value afterwards.")
sb.subheader("Biomass composition")
sb.caption("Ultimate analysis, dry basis")
sb.number_input("Carbon, C (wt%)", 0.0, 100.0, step=0.1, key="C", format="%.2f")
sb.number_input("Hydrogen, H (wt%)", 0.0, 100.0, step=0.1, key="H", format="%.2f")
sb.number_input("Nitrogen, N (wt%)", 0.0, 100.0, step=0.1, key="N", format="%.2f")
sb.number_input("Sulphur, S (wt%)", 0.0, 100.0, step=0.05, key="S", format="%.2f")
sb.caption("Proximate analysis")
sb.number_input("Ash (wt%, dry)", 0.0, 100.0, step=0.1, key="Ash", format="%.2f")
sb.checkbox("Calculate O by difference (O = 100 - C - H - N - S - Ash)", key="auto_O")
if st.session_state["auto_O"]:
    st.session_state["O"] = float(np.clip(round(100 - sum(st.session_state[k] for k in ("C", "H", "N", "S", "Ash")), 2), 0, 100))
sb.number_input("Oxygen, O (wt%, dry)", 0.0, 100.0, step=0.1, key="O", format="%.2f", disabled=st.session_state["auto_O"])
sb.number_input("Moisture (wt%, as received)", 0.0, 100.0, step=0.5, key="Moist", format="%.2f")
sb.number_input("Volatile matter, VM (wt%, dry)", 0.0, 100.0, step=0.5, key="VM", format="%.2f")
sb.checkbox("Calculate FC by difference (FC = 100 - VM - Ash)", key="auto_FC")
if st.session_state["auto_FC"]:
    st.session_state["FC"] = float(np.clip(round(100 - st.session_state["VM"] - st.session_state["Ash"], 2), 0, 100))
sb.number_input("Fixed carbon, FC (wt%, dry)", 0.0, 100.0, step=0.5, key="FC", format="%.2f", disabled=st.session_state["auto_FC"])

sb.subheader("Operating conditions")
sb.slider("Gasification temperature (°C)", 500, 920, step=10, key="T")
sb.slider("Steam-to-biomass ratio, S/B (kg steam / kg biomass)", 0.1, 3.1, step=0.05, key="SB")
sb.radio("Gasifier type", ["Fixed bed", "Fluidized bed"], key="gtype", horizontal=True)
sb.divider()
sb.caption(f"{COURSE}\n\n{AUTHORS}")

# current input row
row = {KEYS[k]: float(st.session_state[k]) for k in KEYS}
row[F_T] = float(st.session_state["T"])
row[F_SB] = float(st.session_state["SB"])
row[F_FL] = 1.0 if st.session_state["gtype"] == "Fluidized bed" else 0.0

# =============================================================== HEADER + 1. INTRODUCTION
st.markdown(
    f"""<div class="banner"><h1>Biomass Steam Gasification: H₂ Content Predictor</h1>
    <p>Machine-learning model trained on literature data | {COURSE}</p></div>""",
    unsafe_allow_html=True,
)
st.header("1. Introduction and features")
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(
        """
**Chemical engineering problem.** Biomass (agricultural residues such as rice husk, wheat straw, bagasse) can be converted
with steam at 500-920 °C into a gas rich in hydrogen. The H₂ content of that gas depends on the biomass composition, the
temperature, the steam-to-biomass ratio and the reactor type. Equilibrium models tend to over-predict H₂, and kinetic models need
many parameters that are rarely known, so we let a machine-learning model learn the relation directly from published experiments.

**ML task.** Regression: predict the **H₂ content of the dry product gas (mol%)** from 12 inputs.

**System boundary.** Steam gasification of biomass in a fixed-bed or fluidized-bed gasifier. The model sees only the inputs in the
sidebar. It does **not** know about pressure, catalysts or CO₂ sorbents, bed material, particle size, reactor scale, tar or char.
It is therefore a **screening tool**, not a design tool.
"""
    )
with c2:
    st.markdown(
        """
**What this tool can do**
- Predict H₂ (mol%) for any biomass composition and operating condition (inputs with units in the sidebar)
- Warn when inputs are inconsistent or outside the training range
- Show how H₂ responds to temperature and S/B (live, for *your* feedstock)
- Show which inputs drive the prediction
- Show how accurate the model really is, including for unseen biomass

**How to use:** (1) pick a feedstock or type your own composition, (2) set T, S/B and gasifier type, (3) read the
prediction and the engineering analysis below.
"""
    )
st.caption(f"Training data: {len(df)} experiments from {df.Source_DOI.nunique()} papers and {df.Feedstock_ID.nunique()} distinct "
           f"feedstocks. Model: {meta['model']} ({model_note}).")

# =============================================================== 2. PREDICTION
st.header("2. Live model prediction")

# input checks
msgs = []
ult = row[F_C] + row[F_H] + row[F_N] + row[F_S] + row[F_O] + row[F_ASH]
prox = row[F_VM] + row[F_FC] + row[F_ASH]
if abs(ult - 100) > 2:
    msgs.append(f"C + H + N + S + O + Ash = {ult:.1f} wt% (should be about 100).")
if abs(prox - 100) > 2:
    msgs.append(f"VM + FC + Ash = {prox:.1f} wt% (should be about 100 on a dry basis).")
out_of_range = [c for c in FEATURES[:11] if not (RANGES[c][0] - 1e-9 <= row[c] <= RANGES[c][1] + 1e-9)]
if out_of_range:
    msgs.append("Outside the range seen in training (prediction = extrapolation, treat with caution): "
                + "; ".join(f"{c} = {row[c]:.2f} (training {RANGES[c][0]:.2f} to {RANGES[c][1]:.2f})" for c in out_of_range))
for m in msgs:
    st.warning(m)

pred = float(predict([row])[0])
spread = tree_spread(row)
q25, q50, q75 = y_all.quantile([0.25, 0.5, 0.75])
level = "lower than" if pred < q25 else "higher than" if pred > q75 else "within the typical range of"
k1, k2, k3, k4 = st.columns(4)
k1.metric("Predicted H₂ in product gas", f"{pred:.1f} mol%")
k2.metric("Typical error, biomass NOT in training", f"± {nested['RMSE']:.1f} mol%", help="Nested cross-validation RMSE, feedstocks held out")
k3.metric("Typical error, biomass similar to training", f"± {mA['RMSE']:.1f} mol%", help="Hold-out RMSE, random split (scenario A)")
k4.metric("Disagreement between trees", "n/a" if spread is None else f"{spread:.1f} mol%",
          help="Standard deviation of the individual tree predictions. Larger = less certain.")
st.markdown(f"""<div class="card">The predicted H₂ content is <b>{level}</b> the values in the data set
(middle 50 % of experiments: {q25:.0f}-{q75:.0f} mol%, median {q50:.0f} mol%). Because paper-to-paper differences are large,
read the result as <b>{pred:.0f} mol% ± about {mA['RMSE']:.0f}-{nested['RMSE']:.0f} mol%</b>, not as an exact value.</div>""",
            unsafe_allow_html=True)

fig, ax = plt.subplots(figsize=(8, 2.6))
ax.hist(y_all, bins=18, color=TEAL, alpha=0.8, edgecolor="white")
ax.axvline(pred, color=RUST, lw=3, label=f"Your prediction: {pred:.1f} mol%")
ax.axvspan(pred - mA["RMSE"], pred + mA["RMSE"], color=RUST, alpha=0.12)
ax.set_xlabel("H₂ in product gas (mol%)"); ax.set_ylabel("Number of experiments"); ax.legend()
ax.set_title("Where the prediction sits in the training data")
st.pyplot(fig); plt.close(fig)

out_df = pd.DataFrame([{**row, "Predicted H2 (mol%)": pred}])
st.download_button("Download this prediction (CSV)", out_df.to_csv(index=False), "h2_prediction.csv", "text/csv")

# =============================================================== 3. MODEL PERFORMANCE
st.header("3. How good is the model?")
st.markdown(
    f"""
**Model card.** {meta['model']} regressor (scikit-learn pipeline with median imputation), tuned by randomised search with
cross-validation. Settings: {PARAM_TEXT}. Targets and inputs are as in the sidebar. CO, CO₂, CH₄ and gas yield were *not* used as inputs
(they are results of the same experiment).

**Two ways of testing** (rows of one biomass look almost identical, so the way we split the data matters):
- **Scenario A, random 80/20 split:** the test rows can come from biomass the model has already seen. It answers
  *"new operating conditions, known biomass"*.
- **Scenario B, split by feedstock:** the test biomass is completely new. It answers *"what happens if a new user enters a new biomass"*.
"""
)
show = metrics.copy()
show["Scenario"] = show["Scenario"].map({"A": "A: known biomass (random split)", "B": "B: unseen biomass (split by feedstock)"})
show = show.rename(columns={"R2": "R²", "RMSE": "RMSE (mol%)", "MAE": "MAE (mol%)", "RMSE % of mean H2": "RMSE as % of mean H₂"})
st.dataframe(show.round(2), hide_index=True)
st.markdown(
    f"""
**What the numbers mean physically**
- **RMSE = {mA['RMSE']:.1f} mol% (A) / {mB['RMSE']:.1f} mol% (B):** typical error of the predicted H₂ content of the gas. The mean H₂ in the data is
  {y_all.mean():.0f} mol% and its standard deviation is {y_all.std():.1f} mol%, so for a new biomass the model is no better than
  always guessing the average.
- **MAE = {mA['MAE']:.1f} / {mB['MAE']:.1f} mol%:** average absolute miss, less influenced by a few large errors.
- **R² = {mA['R2']:.2f} (A) / {mB['R2']:.2f} (B):** share of the variation in H₂ explained. R² below 0 means worse than predicting the average.
  Nested cross-validation (5 groups of unseen feedstocks, tuning inside each fold) gives R² = {nested['R2']:.2f}, RMSE = {nested['RMSE']:.1f} mol%.
- **Baseline vs optimised:** hyper-parameter tuning changed RMSE by less than 0.1 mol%. With only {len(df)} rows the default
  settings were already close to the best, and the search cannot find a real improvement. The limit is the data, not the tuning.
"""
)
cc1, cc2 = st.columns(2)
cc1.image(str(OUT / "02_parity_and_residuals.png"), caption="Parity and residual plots (top row: scenario A, bottom row: scenario B)")
cc2.image(str(OUT / "03_permutation_importance.png"), caption="Permutation importance on the test sets (A left, B right)")

# =============================================================== 4. ENGINEERING ANALYSIS
st.header("4. Engineering analysis and interpretation")
tabs = st.tabs(["Effect of T and S/B", "T-S/B map", "What drives this prediction", "Chemistry behind the trends",
                "Data and limitations"])

T_grid = np.linspace(RANGES[F_T][0], RANGES[F_T][1], 43)
SB_grid = np.linspace(0.1, 3.1, 40)


def sweep(col, grid, fl):
    rows = [{**row, col: g, F_FL: fl} for g in grid]
    return predict(rows)


with tabs[0]:
    st.markdown("All other inputs stay at the values in the sidebar. Dashed = other gasifier type.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    cur_fl = row[F_FL]
    for ax, col, grid, lab, cur in [(axes[0], F_T, T_grid, "Temperature (°C)", row[F_T]),
                                    (axes[1], F_SB, SB_grid, "Steam-to-biomass ratio (kg/kg)", row[F_SB])]:
        for fl, name in [(0.0, "Fixed bed"), (1.0, "Fluidized bed")]:
            ax.plot(grid, sweep(col, grid, fl), lw=3 if fl == cur_fl else 1.5, ls="-" if fl == cur_fl else "--",
                    color=TEAL if fl == 0 else GOLD, label=name)
        ax.scatter([cur], [pred], color=RUST, s=70, zorder=5, label="Your inputs")
        ax.set_xlabel(lab); ax.set_ylabel("Predicted H₂ (mol%)"); ax.legend(); ax.grid(alpha=0.3)
    axes[0].set_title("H₂ vs temperature"); axes[1].set_title("H₂ vs S/B ratio")
    st.pyplot(fig); plt.close(fig)
    pT, pS = sweep(F_T, T_grid, cur_fl), sweep(F_SB, SB_grid, cur_fl)
    t_sl, s_sl = within_feedstock_slopes()
    st.markdown(
        f"""
**Reading the curves for your feedstock.** Raising the temperature from {T_grid[0]:.0f} to {T_grid[-1]:.0f} °C changes the predicted H₂ from
{pT[0]:.1f} to {pT[-1]:.1f} mol% ({pT[-1] - pT[0]:+.1f}). Raising S/B from {SB_grid[0]:.1f} to {SB_grid[-1]:.1f} changes it from
{pS[0]:.1f} to {pS[-1]:.1f} mol% ({pS[-1] - pS[0]:+.1f}).

**Check against the data.** In the {len(t_sl)} experiment series where only temperature was varied for one biomass, H₂ rose with temperature in
{sum(s > 0 for s in t_sl)} of {len(t_sl)} (median {np.median(t_sl):+.1f} mol% per 100 °C). For S/B the same check gives
{sum(s > 0 for s in s_sl)} of {len(s_sl)} series with rising H₂. Inside one feedstock the trends are clear; the model's overall slope can differ because it is
fitted to all papers and feedstocks together.
"""
    )

with tabs[1]:
    n = 28
    Tg, Sg = np.linspace(500, 920, n), np.linspace(0.1, 3.1, n)
    rows = [{**row, F_T: t, F_SB: s} for s in Sg for t in Tg]
    Z = predict(rows).reshape(n, n)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    cs = ax.contourf(Tg, Sg, Z, levels=14, cmap="viridis")
    fig.colorbar(cs, label="Predicted H₂ (mol%)")
    ax.scatter([row[F_T]], [row[F_SB]], color="white", edgecolor=RUST, s=110, zorder=5, label="Your inputs")
    ax.set_xlabel("Temperature (°C)"); ax.set_ylabel("Steam-to-biomass ratio (kg/kg)"); ax.legend()
    ax.set_title(f"Predicted H₂ for your biomass ({st.session_state['gtype'].lower()})")
    st.pyplot(fig); plt.close(fig)
    st.caption("Use the map to see which combination of T and S/B gives the highest predicted H₂. Remember that higher S/B costs steam "
               "(energy), which the model does not account for.")

with tabs[2]:
    st.markdown("Each bar shows how much the prediction changes when **one input is moved by ±10 %** (gasifier type: switched), "
                "everything else fixed and inside the training range.")
    eff = []
    for col in FEATURES[:11]:
        lo, hi = max(row[col] * 0.9, RANGES[col][0]), min(row[col] * 1.1, RANGES[col][1])
        if lo > hi:
            lo = hi = row[col]
        eff.append((col.split(" (")[0].replace("Steam-to-biomass ratio S/B", "S/B").replace("Volatile matter", "VM").replace("Fixed carbon", "FC"),
                    float(predict([{**row, col: lo}])[0] - pred), float(predict([{**row, col: hi}])[0] - pred)))
    flip = float(predict([{**row, F_FL: 1 - row[F_FL]}])[0] - pred)
    eff.append(("Gasifier type (switch)", flip, 0.0))
    eff.sort(key=lambda e: max(abs(e[1]), abs(e[2])))
    fig, ax = plt.subplots(figsize=(8, 5))
    names = [e[0] for e in eff]
    ax.barh(names, [e[1] for e in eff], color=TEAL, label="input -10 %")
    ax.barh(names, [e[2] for e in eff], color=GOLD, label="input +10 %")
    ax.axvline(0, color="k", lw=1); ax.set_xlabel("Change in predicted H₂ (mol%)"); ax.legend()
    st.pyplot(fig); plt.close(fig)
    st.caption("Caution: composition variables are linked (C, O, VM, FC describe the same biomass), so changing one alone is not a "
               "physical experiment. Use this chart to see model sensitivity, not as proof of cause.")

with tabs[3]:
    st.markdown(
        """
**Temperature.** The main reactions that make H₂ are endothermic: steam reforming of hydrocarbons (CH₄ + H₂O ⇌ CO + 3H₂) and char gasification
(C + H₂O → CO + H₂). By Le Chatelier's principle a higher temperature moves them towards products, and it also cracks tars into lighter gases.
The water-gas shift reaction (CO + H₂O ⇌ CO₂ + H₂) is slightly exothermic, so at very high temperature it works against H₂, which is why the
curve can flatten.

**Steam-to-biomass ratio.** More steam pushes the water-gas shift towards H₂ and CO₂ and favours reforming, so CO falls and H₂ rises. The gain
becomes smaller at high S/B, and the extra steam costs energy and lowers the reactor temperature. A good operating point is a compromise.

**Biomass composition.** Fuels with more hydrogen and volatile matter release more light gases. High ash (alkali and alkaline-earth metals)
can catalyse gasification. Moisture acts as extra steam but also cools the bed. N and S hardly change H₂ but end up as NH₃ and H₂S.

**Gasifier type.** Fluidized beds mix solids and gas well and keep the temperature uniform, which usually gives higher conversion. In this data set
fluidized-bed experiments do show a higher average H₂ than fixed-bed ones, but type is also mixed up with *which paper* the data came from
(different set-ups and measurement bases), so the model cannot separate the two effects.
"""
    )

with tabs[4]:
    st.markdown(
        f"""
**Data set.** {len(df)} experiments, {df.Source_DOI.nunique()} papers, {df.Feedstock_ID.nunique()} distinct feedstocks, T = {RANGES[F_T][0]:.0f}-{RANGES[F_T][1]:.0f} °C,
S/B = {RANGES[F_SB][0]:.2f}-{RANGES[F_SB][1]:.2f}. It was compiled from the literature and cleaned: imputed values, duplicates and rows whose gas composition
did not add up were removed; proximate analyses were put on one dry basis. Missing CO, CO₂, CH₄ and gas yield were left as they are (not needed for H₂).

**Why the accuracy is limited**
- The paper alone explains **{share_explained('Source_DOI') * 100:.0f} %** of the variation in H₂, and the feedstock alone **{share_explained('Feedstock_ID') * 100:.0f} %**:
  results from different laboratories differ for reasons that are not in the inputs (catalyst or bed material, pressure, particle size, measurement basis).
- Only {df.Feedstock_ID.nunique()} different biomass compositions were available, too few to learn how composition affects H₂ for a new biomass.
- No tar, char or energy information is predicted.

**Intended use.** Quick screening of how H₂ responds to temperature and steam within 500-920 °C and S/B 0.1-3.1. Do not use it for plant design or for
conditions outside the training range. Next steps would be more feedstocks, extra columns (catalyst, bed material, pressure) and, for our final-year
project, data generated by process simulation of chemical-looping gasification.
"""
    )
    st.dataframe(pd.DataFrame({"Input": list(RANGES), "Min": [v[0] for v in RANGES.values()],
                               "Max": [v[1] for v in RANGES.values()], "Median": [v[2] for v in RANGES.values()]}).round(2),
                 hide_index=True)
