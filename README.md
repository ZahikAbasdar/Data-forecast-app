# 🧹 CleanCast — Event Cleaning Requirement Predictor

An AI-powered Streamlit dashboard that predicts **post-event cleaning requirements**
(waste generated, staff needed, cleaning time) using **Random Forest Regressors**.

---

## 📁 Project Structure

```
cleancast/
├── app.py              ← Main Streamlit application (single file)
├── requirements.txt    ← Python dependencies
└── README.md           ← This file
```

---

## ⚡ Quick Start (Windows)

### Step 1 — Install Python 3.10 or higher
Download from https://www.python.org/downloads/

### Step 2 — Open PowerShell in this folder
Right-click inside the `cleancast` folder → "Open in Terminal"

### Step 3 — Install dependencies
```powershell
pip install -r requirements.txt
```

### Step 4 — Run the app
```powershell
python -m streamlit run app.py
```

A browser tab will open automatically at **http://localhost:8501**

---

## 🚀 Quick Start (Mac / Linux)

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

---

## 📊 Features

| Page | Description |
|---|---|
| 🏠 Home | Overview, KPI cards, sample dataset, statistics |
| 🔮 Prediction | Input form → AI predictions + gauge + comparison chart |
| 📊 Analytics | 6 interactive Plotly charts exploring the dataset |
| 🧪 Model Performance | R² scores, MAE, feature importance, radar chart |

---

## 🤖 Machine Learning Details

- **Algorithm**: `RandomForestRegressor` (scikit-learn)
- **Trees**: 200 per model
- **Max Depth**: 12
- **Models**: 3 separate RF models for each target:
  - `waste_generated_kg`
  - `cleaning_staff_required`
  - `cleaning_time_hours`
- **Dataset**: 1 200-row synthetic dataset generated with domain-aware multipliers
- **Split**: 80% train / 20% test
- **Metrics**: R² Score + Mean Absolute Error (MAE)

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| streamlit | Web UI framework |
| pandas | Data manipulation |
| numpy | Numerical computing |
| scikit-learn | Machine learning (RandomForest) |
| matplotlib | Feature importance bar charts |
| plotly | Interactive analytics charts |

---

## 🛠️ Troubleshooting

**"streamlit is not recognized"**
→ Use `python -m streamlit run app.py` instead of `streamlit run app.py`

**"ModuleNotFoundError"**
→ Run `pip install -r requirements.txt` again

**App opens but shows blank page**
→ Wait 5-10 seconds for models to train on first load

---

## 📝 Notes

- All data is **synthetic** — generated programmatically on each run
- Models are cached with `@st.cache_resource` so they train only once per session
- No external datasets or API keys required
