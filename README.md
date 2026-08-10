# 🧹 CleanCast — AI Event Cleaning Intelligence Platform  

> Predict. Optimize AND Execute.  
> Turning post-event chaos into precision.

---

## 🌐 Live Demo  

🚀 **Render Deployment:** https://cleancast-app.onrender.com  
💻 **GitHub Repository:** https://github.com/ZahikAbasdar/Data-forecast-app  

---

## 🧠 What is CleanCast?

CleanCast is an AI-powered decision intelligence platform that predicts **post-event cleaning requirements** with high accuracy.

Instead of guesswork, it delivers **data-driven forecasts** for:
- Waste generated  
- Cleaning staff required  
- Cleaning time  

Think of it as a **digital operations brain for event management**.

---

## ⚡ Why CleanCast?

Event operations often suffer from:
- 💸 Overstaffing or understaffing  
- ⏳ Inefficient planning  
- 📉 Lack of predictive insights  

CleanCast eliminates uncertainty by transforming raw inputs into **actionable intelligence**.

---

## 🧪 Core Capabilities

### 🔮 Smart Prediction Engine
- AI-driven forecasting using Random Forest models  
- Multi-target predictions in real time  

### 📊 Interactive Analytics Dashboard
- 6+ dynamic visualizations using Plotly  
- Pattern discovery across event scenarios  

### 🧠 Machine Learning Core
- Separate models for each output variable  
- Optimized for performance and accuracy  

### ⚙️ Real-Time Decision Support
- Instant results from user inputs  
- KPI cards, gauges, and comparison charts  

---

## 🏗️ System Architecture

---

## 🤖 Machine Learning Details

| Component | Details |
|----------|--------|
| Algorithm | RandomForestRegressor |
| Models | 3 independent models |
| Trees | 200 |
| Max Depth | 12 |
| Dataset | 1200 synthetic samples |
| Split | 80% Train / 20% Test |
| Metrics | R² Score, MAE |

---

## 📊 Feature Highlights

- 📈 KPI-based dashboard  
- 🎯 Gauge visualizations for predictions  
- 📉 Comparative analytics charts  
- 🧠 Feature importance analysis  
- ⚡ Cached model training for speed  

---

## 🚀 Deployment (Render)

This app is deployed on Render.

### ⚙️ Configuration Used

**Build Command**
```bash
pip install -r requirements.txt
streamlit run app.py --server.port=10000 --server.address=0.0.0.0
cleancast/
├── app.py
├── requirements.txt
└── README.md

🧰 Tech Stack
Frontend: Streamlit
Backend: Python
Machine Learning: Scikit-learn
Visualization: Plotly, Matplotlib
Deployment: Render
🛠️ Run Locally
pip install -r requirements.txt
python -m streamlit run app.py

🧠 Design Philosophy

CleanCast is built on three principles:

Simplicity of input
Power of prediction
Clarity of insights
🔮 Future Scope
Real-world dataset integration
Advanced ML models (XGBoost, Deep Learning)
API-based prediction service
Multi-event forecasting system
Mobile-friendly UI
👨‍💻 Author

Zahik Abas
Data Analyst & Software Engineer
