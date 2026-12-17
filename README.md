---
title: Biomass Gasification H2 Predictor
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: streamlit
app_file: app.py
pinned: false
---

# Biomass steam gasification: H2 content predictor (Stage 3)

ChE442 - Machine Learning for Chemical Engineering, end-to-end ML project.

**Files**
- `app.py` - the web app (Streamlit)
- `ml_outputs/` - trained model, metrics and figures made by `ML_Pipeline_Stage2.py`
- `Training_dataset_cleaned.xlsx` - cleaned data set (sheet `Clean_Data`)
- `ML_Pipeline_Stage2.py` - Stage 2 script (needs `scipy` as well to run)

**Run on your own computer**
```
pip install -r requirements.txt
streamlit run app.py
```

**Edit before submitting:** the `AUTHORS` line at the top of `app.py` (partner name and registration number).

If you re-run `ML_Pipeline_Stage2.py`, copy the new `ml_outputs/` folder here so that the numbers in the app match your run.
