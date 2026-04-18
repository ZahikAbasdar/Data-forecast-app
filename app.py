# ============================================================
#  CleanCast — Cleaning / Housekeeping Requirement Predictor
#  After Major Events
# ============================================================
#  Run: python -m streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CleanCast · Event Cleaning Predictor",
    page_icon="🧹",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg:     #0d0f14;
    --surf:   #161a23;
    --surf2:  #1e2330;
    --acc:    #4fffb0;
    --acc2:   #00c8ff;
    --warn:   #ffb347;
    --danger: #ff6b9d;
    --txt:    #e8eaf0;
    --muted:  #7a8099;
    --border: rgba(79,255,176,0.18);
}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background: var(--bg) !important;
    color: var(--txt) !important;
    font-family: 'DM Sans', sans-serif;
}

/* Hide default sidebar completely */
[data-testid="stSidebar"] { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }

/* ── TOP NAV BAR ── */
.topnav {
    display: flex;
    align-items: center;
    gap: 6px;
    background: var(--surf);
    border-bottom: 1px solid var(--border);
    padding: 10px 24px;
    margin: -1rem -1rem 2rem -1rem;
    position: sticky;
    top: 0;
    z-index: 999;
}
.topnav .brand {
    font-family: 'DM Serif Display', serif;
    font-size: 1.25rem;
    color: var(--acc);
    margin-right: 24px;
    white-space: nowrap;
}
.topnav .brand span { color: var(--txt); font-size: 0.8rem; }

/* Streamlit tab styling override */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: var(--surf);
    border-bottom: 1px solid var(--border);
    padding: 0 8px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    border-radius: 8px 8px 0 0;
    padding: 10px 20px !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
    border: none !important;
    transition: color 0.2s, background 0.2s;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--txt) !important;
    background: rgba(79,255,176,0.06) !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(79,255,176,0.12) !important;
    color: var(--acc) !important;
    border-bottom: 2px solid var(--acc) !important;
}
.stTabs [data-baseweb="tab-highlight"] { display: none !important; }
.stTabs [data-baseweb="tab-border"]    { display: none !important; }

/* Metric cards */
[data-testid="metric-container"] {
    background: var(--surf2);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1rem 1.2rem !important;
}
[data-testid="stMetricValue"] { color: var(--acc) !important; font-size: 2rem !important; }
[data-testid="stMetricLabel"] { color: var(--muted) !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, var(--acc), var(--acc2));
    color: #000 !important;
    font-weight: 600;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.6rem;
    transition: transform .15s, box-shadow .15s;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(79,255,176,.35);
}

hr { border-color: var(--border) !important; }

.page-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.8rem;
    color: var(--txt);
    line-height: 1.1;
}
.section-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.75rem;
    color: var(--acc);
    margin-bottom: .2rem;
}
.section-sub { color: var(--muted); font-size: .92rem; margin-bottom: 1.4rem; }

.pred-card {
    background: linear-gradient(135deg, var(--surf2), #1a2535);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1.6rem 1.8rem;
    text-align: center;
}
.pred-card .val {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    color: var(--acc);
    line-height: 1.1;
}
.pred-card .lbl { color: var(--muted); font-size: .88rem; margin-top: .4rem; }

.how-card {
    background: var(--surf2);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
}
.how-card .icon { font-size: 2rem; }
.how-card .htitle { font-size: 1.05rem; font-weight: 600; margin: .5rem 0 .3rem; color: var(--txt); }
.how-card .hdesc  { color: var(--muted); font-size: .88rem; }

.info-box {
    background: rgba(79,255,176,.06);
    border-left: 3px solid var(--acc);
    border-radius: 0 12px 12px 0;
    padding: .9rem 1.2rem;
    margin: 1rem 0;
    font-size: .92rem;
    color: var(--muted);
}

.kpi-pill {
    background: var(--surf2);
    border: 1px solid var(--border);
    border-radius: 50px;
    padding: .25rem .85rem;
    font-size: .82rem;
    color: var(--acc);
    display: inline-block;
    margin: .15rem;
}

#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
# DATASET
# ═════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def generate_dataset(n: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    event_types = ["Concert", "Wedding", "Sports", "Festival"]
    weathers    = ["Sunny", "Cloudy", "Rainy", "Windy"]

    event_type = rng.choice(event_types, n)
    weather    = rng.choice(weathers, n)
    attendees  = rng.integers(50, 5001, n).astype(float)
    duration   = rng.uniform(1, 12, n)
    venue_size = rng.integers(500, 20001, n).astype(float)

    em = {"Concert": 1.4, "Wedding": 0.8, "Sports": 1.2, "Festival": 1.7}
    wm = {"Sunny": 1.0,   "Cloudy": 1.05, "Rainy": 1.3,  "Windy": 1.15}
    ev = np.array([em[e] for e in event_type])
    wv = np.array([wm[w] for w in weather])

    waste = (attendees * 0.45 * ev * wv + duration * 12
             + venue_size * 0.01 + rng.normal(0, 20, n)).clip(10).round(1)
    staff = ((waste / 180) * ev + duration * 0.3
             + rng.normal(0, 0.8, n)).clip(1).round(0).astype(int).astype(float)
    clean_time = (waste / 95 + staff * 0.15 + venue_size / 4500
                  + rng.normal(0, 0.4, n)).clip(0.5).round(2)

    return pd.DataFrame({
        "event_type":               event_type,
        "attendees":                attendees.astype(int),
        "duration_hours":           duration.round(1),
        "venue_size_sqm":           venue_size.astype(int),
        "weather":                  weather,
        "waste_generated_kg":       waste,
        "cleaning_staff_required":  staff.astype(int),
        "cleaning_time_hours":      clean_time,
    })


# ═════════════════════════════════════════════════════════════
# MODEL TRAINING
# ═════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def train_models(df: pd.DataFrame):
    le_event   = LabelEncoder()
    le_weather = LabelEncoder()

    df2 = df.copy()
    df2["event_enc"]   = le_event.fit_transform(df["event_type"])
    df2["weather_enc"] = le_weather.fit_transform(df["weather"])

    feature_cols = ["event_enc","attendees","duration_hours","venue_size_sqm","weather_enc"]
    feat_labels  = {"event_enc":"Event Type","attendees":"Attendees",
                    "duration_hours":"Duration (h)","venue_size_sqm":"Venue Size",
                    "weather_enc":"Weather"}
    targets = {
        "waste_generated_kg":      "Waste (kg)",
        "cleaning_staff_required": "Staff Required",
        "cleaning_time_hours":     "Cleaning Time (h)",
    }

    X = df2[feature_cols]
    models, perf = {}, {}

    for col, label in targets.items():
        y = df2[col]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        rf = RandomForestRegressor(n_estimators=200, max_depth=12,
                                   min_samples_leaf=3, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        y_pred = rf.predict(X_te)
        models[col] = rf
        perf[col] = {
            "label":       label,
            "r2":          round(r2_score(y_te, y_pred), 4),
            "mae":         round(mean_absolute_error(y_te, y_pred), 3),
            "importances": rf.feature_importances_,
            "feat_labels": [feat_labels[f] for f in feature_cols],
        }

    return models, le_event, le_weather, feature_cols, perf


# ─────────────────────────────────────────────────────────────
# Load data & models
# ─────────────────────────────────────────────────────────────
with st.spinner("⚙️  Training models … (first load only)"):
    df = generate_dataset(1200)
    models, le_event, le_weather, feature_cols, perf = train_models(df)

EVENT_COLOURS = {"Concert":"#4fffb0","Wedding":"#00c8ff","Sports":"#ffb347","Festival":"#ff6b9d"}
MODEL_COLOURS = ["#4fffb0","#00c8ff","#ffb347"]

# ─────────────────────────────────────────────────────────────
# HEADER BAR
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class='topnav'>
    <div class='brand'>🧹 CleanCast <span>· Event Cleaning Predictor</span></div>
</div>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════
# TAB NAVIGATION  ← replaces sidebar, always visible
# ═════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠  Home",
    "🔮  Prediction",
    "📊  Analytics",
    "🧪  Model Performance",
])


# ═════════════════════════════════════════════════════════════
# TAB 1 — HOME
# ═════════════════════════════════════════════════════════════
with tab1:
    st.markdown("""
    <div style='padding:1.5rem 0 .6rem;'>
        <div class='page-title'>
            Post-Event <span style='color:#4fffb0;'>Cleaning</span><br>
            Requirement Predictor
        </div>
        <p style='color:#7a8099;margin-top:.9rem;max-width:620px;font-size:.97rem;'>
            Enter your event details and get instant AI-powered estimates for
            <b style='color:#e8eaf0;'>waste generated</b>,
            <b style='color:#e8eaf0;'>cleaning staff needed</b>, and
            <b style='color:#e8eaf0;'>total cleaning hours</b> —
            powered by Random Forest regressors trained on 1 200 synthetic records.
        </p>
    </div>
    """, unsafe_allow_html=True)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Dataset Rows",    f"{len(df):,}")
    k2.metric("ML Models",       "3 × RF")
    k3.metric("Trees per Model", "200")
    k4.metric("Best R²",         f"{max(v['r2'] for v in perf.values()):.3f}")
    k5.metric("Event Types",     df["event_type"].nunique())

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### ⚙️  How It Works")
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("📥","Enter Event Info",     "Select type, attendees, duration, venue, weather."),
        ("🔢","Feature Encoding",     "Categorical inputs label-encoded automatically."),
        ("🤖","RF Inference",         "3 Random Forest models produce each estimate."),
        ("📋","Actionable Estimates", "View waste, staff & time — ready for planning."),
    ]
    for col, (icon, title, desc) in zip([c1,c2,c3,c4], cards):
        col.markdown(f"""
        <div class='how-card'>
            <div class='icon'>{icon}</div>
            <div class='htitle'>{title}</div>
            <div class='hdesc'>{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📋  Sample Dataset  *(first 10 rows)*")
    st.dataframe(
        df.head(10).style.format({
            "waste_generated_kg":   "{:.1f}",
            "cleaning_time_hours":  "{:.2f}",
            "duration_hours":       "{:.1f}",
        }),
        use_container_width=True, hide_index=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📊  Dataset Statistics")
    st.dataframe(
        df[["attendees","duration_hours","venue_size_sqm",
            "waste_generated_kg","cleaning_staff_required","cleaning_time_hours"]]
        .describe().round(2),
        use_container_width=True,
    )


# ═════════════════════════════════════════════════════════════
# TAB 2 — PREDICTION
# ═════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-title'>🔮 Make a Prediction</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Fill in your event details and click Predict.</div>", unsafe_allow_html=True)

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            event_type  = st.selectbox("Event Type", sorted(df["event_type"].unique()))
            attendees_v = st.slider("Number of Attendees", 50, 5000, 500, 50)
            duration_v  = st.number_input("Duration (hours)", 1.0, 24.0, 4.0, 0.5)

        with col2:
            weather_v = st.selectbox("Weather Condition", sorted(df["weather"].unique()))
            venue_v   = st.number_input("Venue Size (sq metres)", 500, 20000, 3000, 100)

        submitted = st.form_submit_button("🔮  Predict Cleaning Requirements", use_container_width=True)

    if submitted:
        ev_enc  = le_event.transform([event_type])[0]
        wth_enc = le_weather.transform([weather_v])[0]
        X_in    = np.array([[ev_enc, attendees_v, duration_v, venue_v, wth_enc]])

        waste_pred = max(0.0, models["waste_generated_kg"].predict(X_in)[0])
        staff_pred = max(1,   round(models["cleaning_staff_required"].predict(X_in)[0]))
        time_pred  = max(0.5, models["cleaning_time_hours"].predict(X_in)[0])

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### ✅  Prediction Results")
        st.markdown("<hr>", unsafe_allow_html=True)

        r1, r2, r3 = st.columns(3)
        r1.markdown(f"""<div class='pred-card'>
            <div style='font-size:1.8rem;'>🗑️</div>
            <div class='val'>{waste_pred:,.1f}</div>
            <div class='lbl'>Estimated Waste (kg)</div>
        </div>""", unsafe_allow_html=True)
        r2.markdown(f"""<div class='pred-card'>
            <div style='font-size:1.8rem;'>👷</div>
            <div class='val'>{staff_pred}</div>
            <div class='lbl'>Cleaning Staff Required</div>
        </div>""", unsafe_allow_html=True)
        r3.markdown(f"""<div class='pred-card'>
            <div style='font-size:1.8rem;'>⏱️</div>
            <div class='val'>{time_pred:.1f} h</div>
            <div class='lbl'>Estimated Cleaning Time</div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div class='info-box' style='margin-top:1.4rem;'>
            ℹ️ A <b>{event_type}</b> with <b>{attendees_v:,} attendees</b> at a
            <b>{venue_v:,} m² venue</b>, lasting <b>{duration_v}h</b>
            under <b>{weather_v}</b> conditions → <b>{waste_pred:,.1f} kg</b> waste,
            <b>{staff_pred} staff</b> for ~<b>{time_pred:.1f} hours</b>.
        </div>""", unsafe_allow_html=True)

        # Gauges
        fig_g = go.Figure()
        fig_g.add_trace(go.Indicator(
            mode="gauge+number", value=waste_pred,
            title={"text":"Waste (kg)","font":{"color":"#7a8099","size":13}},
            gauge={"axis":{"range":[0, float(df["waste_generated_kg"].max())], "tickcolor":"#7a8099"},
                   "bar":{"color":"#4fffb0"}, "bgcolor":"#1e2330",
                   "bordercolor":"rgba(79,255,176,.25)",
                   "steps":[{"range":[0,600],"color":"#1a2535"},
                             {"range":[600,1500],"color":"#1e2d3d"},
                             {"range":[1500,float(df["waste_generated_kg"].max())],"color":"#223040"}]},
            number={"font":{"color":"#4fffb0"}},
            domain={"x":[0,0.44],"y":[0,1]},
        ))
        fig_g.add_trace(go.Indicator(
            mode="gauge+number", value=time_pred,
            title={"text":"Cleaning Time (h)","font":{"color":"#7a8099","size":13}},
            gauge={"axis":{"range":[0, float(df["cleaning_time_hours"].max())], "tickcolor":"#7a8099"},
                   "bar":{"color":"#00c8ff"}, "bgcolor":"#1e2330",
                   "bordercolor":"rgba(0,200,255,.25)",
                   "steps":[{"range":[0,8],"color":"#1a2535"},
                             {"range":[8,18],"color":"#1e2d3d"},
                             {"range":[18,float(df["cleaning_time_hours"].max())],"color":"#223040"}]},
            number={"font":{"color":"#00c8ff"}},
            domain={"x":[0.56,1],"y":[0,1]},
        ))
        fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            height=300, margin=dict(t=40,b=10,l=20,r=20))
        st.plotly_chart(fig_g, use_container_width=True)

        # Comparison bar
        st.markdown("#### 📈  Your Event vs Dataset Average")
        avg_waste = df["waste_generated_kg"].mean()
        avg_staff = df["cleaning_staff_required"].mean()
        avg_time  = df["cleaning_time_hours"].mean()
        fig_cmp = go.Figure(data=[
            go.Bar(name="Your Event",      x=["Waste (kg)","Staff","Time (h)"],
                   y=[waste_pred, staff_pred, time_pred], marker_color="#4fffb0"),
            go.Bar(name="Dataset Avg",     x=["Waste (kg)","Staff","Time (h)"],
                   y=[avg_waste, avg_staff, avg_time],    marker_color="#00c8ff", opacity=0.65),
        ])
        fig_cmp.update_layout(barmode="group", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="#161a23", font_color="#e8eaf0", height=340,
                              legend=dict(bgcolor="rgba(0,0,0,0)"),
                              yaxis=dict(gridcolor="#1e2330"), xaxis=dict(gridcolor="#1e2330"))
        st.plotly_chart(fig_cmp, use_container_width=True)


# ═════════════════════════════════════════════════════════════
# TAB 3 — ANALYTICS
# ═════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-title'>📊 Analytics Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Explore patterns in the 1 200-row event cleaning dataset.</div>", unsafe_allow_html=True)

    # 1 — Attendees vs Waste
    st.markdown("#### 1 · Attendees vs Waste Generated")
    fig1 = px.scatter(df, x="attendees", y="waste_generated_kg", color="event_type",
                      color_discrete_map=EVENT_COLOURS, opacity=0.5,
                      labels={"attendees":"Attendees","waste_generated_kg":"Waste (kg)",
                              "event_type":"Event"},
                      template="plotly_dark")
    fig1.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#161a23",
                       font_color="#e8eaf0", height=420, legend=dict(bgcolor="rgba(0,0,0,0)"))
    fig1.update_xaxes(gridcolor="#1e2330")
    fig1.update_yaxes(gridcolor="#1e2330")
    st.plotly_chart(fig1, use_container_width=True)

    # 2 — Event Type vs Staff
    st.markdown("#### 2 · Event Type vs Cleaning Staff Required")
    agg = (df.groupby("event_type")["cleaning_staff_required"]
             .agg(["mean","median","std"]).reset_index()
             .rename(columns={"mean":"Mean","median":"Median","std":"StdDev"}))
    fig2 = go.Figure()
    for col_name, colour in [("Mean","#4fffb0"),("Median","#00c8ff")]:
        fig2.add_trace(go.Bar(x=agg["event_type"], y=agg[col_name],
                              name=col_name, marker_color=colour, opacity=0.85))
    fig2.add_trace(go.Scatter(x=agg["event_type"], y=agg["StdDev"],
                              name="Std Dev", mode="lines+markers",
                              line=dict(color="#ffb347",width=2,dash="dot"),
                              marker=dict(size=8), yaxis="y2"))
    fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#161a23",
                       font_color="#e8eaf0", barmode="group", height=380,
                       yaxis=dict(title="Staff Count",gridcolor="#1e2330"),
                       yaxis2=dict(title="Std Dev",overlaying="y",side="right",gridcolor="#1e2330"),
                       legend=dict(bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(fig2, use_container_width=True)

    # 3 — Venue Size vs Cleaning Time
    st.markdown("#### 3 · Venue Size vs Cleaning Time")
    df_copy = df.copy()
    bins  = [0, 2500, 5000, 10000, 20001]
    blbls = ["< 2 500 m²","2 500–5 000 m²","5 000–10 000 m²","> 10 000 m²"]
    df_copy["venue_band"] = pd.cut(df_copy["venue_size_sqm"], bins=bins, labels=blbls)
    fig3 = px.box(df_copy, x="venue_band", y="cleaning_time_hours", color="venue_band",
                  color_discrete_sequence=["#4fffb0","#00c8ff","#ffb347","#ff6b9d"],
                  labels={"venue_band":"Venue Size Band","cleaning_time_hours":"Cleaning Time (h)"},
                  template="plotly_dark")
    fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#161a23",
                       font_color="#e8eaf0", showlegend=False, height=380)
    fig3.update_xaxes(gridcolor="#1e2330")
    fig3.update_yaxes(gridcolor="#1e2330")
    st.plotly_chart(fig3, use_container_width=True)

    # 4 — Heatmap
    st.markdown("#### 4 · Weather × Event Type — Average Waste Heatmap")
    pivot = df.pivot_table(values="waste_generated_kg", index="weather",
                           columns="event_type", aggfunc="mean").round(1)
    fig4 = px.imshow(pivot,
                     color_continuous_scale=[[0,"#161a23"],[0.5,"#005540"],[1,"#4fffb0"]],
                     text_auto=True, aspect="auto",
                     labels=dict(color="Avg Waste (kg)"), template="plotly_dark")
    fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#161a23",
                       font_color="#e8eaf0", height=340)
    st.plotly_chart(fig4, use_container_width=True)

    # 5 — Distributions
    st.markdown("#### 5 · Target Variable Distributions")
    fig5 = make_subplots(rows=1, cols=3,
                         subplot_titles=["Waste (kg)","Staff Required","Cleaning Time (h)"])
    for i, (col_name, colour) in enumerate(zip(
        ["waste_generated_kg","cleaning_staff_required","cleaning_time_hours"],
        ["#4fffb0","#00c8ff","#ffb347"],
    ), 1):
        fig5.add_trace(go.Histogram(x=df[col_name], marker_color=colour,
                                    opacity=0.82, nbinsx=35, name=col_name), row=1, col=i)
    fig5.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#161a23",
                       font_color="#e8eaf0", showlegend=False, height=360)
    fig5.update_xaxes(gridcolor="#1e2330")
    fig5.update_yaxes(gridcolor="#1e2330")
    st.plotly_chart(fig5, use_container_width=True)

    # 6 — Duration vs Cleaning Time
    st.markdown("#### 6 · Event Duration vs Cleaning Time")
    fig6 = px.scatter(df, x="duration_hours", y="cleaning_time_hours",
                      color="event_type", color_discrete_map=EVENT_COLOURS,
                      size="attendees", size_max=18, opacity=0.55,
                      labels={"duration_hours":"Event Duration (h)",
                              "cleaning_time_hours":"Cleaning Time (h)",
                              "event_type":"Event"},
                      template="plotly_dark")
    fig6.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#161a23",
                       font_color="#e8eaf0", height=420,
                       legend=dict(bgcolor="rgba(0,0,0,0)"))
    fig6.update_xaxes(gridcolor="#1e2330")
    fig6.update_yaxes(gridcolor="#1e2330")
    st.plotly_chart(fig6, use_container_width=True)


# ═════════════════════════════════════════════════════════════
# TAB 4 — MODEL PERFORMANCE
# ═════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-title'>🧪 Model Performance</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Evaluation metrics and feature importances for each RF model.</div>", unsafe_allow_html=True)

    # Metrics table
    st.markdown("### 📈  Evaluation Metrics")
    rows = []
    for col_key, info in perf.items():
        rows.append({
            "Model":    info["label"],
            "R² Score": f"{info['r2']:.4f}",
            "MAE":      f"{info['mae']:.3f}",
            "Rating":   "🟢 Excellent" if info["r2"] > 0.90 else "🟡 Good" if info["r2"] > 0.75 else "🔴 Fair",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Feature importance charts
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🔬  Feature Importance per Model")
    cols3 = st.columns(3)
    for idx, (col_key, info) in enumerate(perf.items()):
        imp   = info["importances"]
        names = info["feat_labels"]
        order = np.argsort(imp)[::-1]
        colour = MODEL_COLOURS[idx]

        fig_fi, ax = plt.subplots(figsize=(4.2, 3.0))
        fig_fi.patch.set_facecolor("#161a23")
        ax.set_facecolor("#161a23")
        ax.barh([names[i] for i in order], [imp[i] for i in order],
                color=colour, alpha=0.85, height=0.55)
        ax.set_xlabel("Importance", color="#7a8099", fontsize=8)
        ax.set_title(info["label"], color="#e8eaf0", fontsize=9, pad=8)
        ax.tick_params(colors="#7a8099", labelsize=7.5)
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e2330")
        ax.xaxis.grid(True, color="#1e2330", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.invert_yaxis()
        plt.tight_layout(pad=0.8)

        with cols3[idx]:
            st.pyplot(fig_fi)
            st.markdown(
                f"<div style='text-align:center;margin-top:-.2rem;'>"
                f"<span class='kpi-pill'>R² {info['r2']:.4f}</span>"
                f"<span class='kpi-pill'>MAE {info['mae']:.2f}</span>"
                f"</div>", unsafe_allow_html=True)
        plt.close(fig_fi)

    # Radar chart
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🕸️  Model Comparison — R² Radar")
    cats = [info["label"] for info in perf.values()]
    r2s  = [info["r2"]    for info in perf.values()]
    fig_r = go.Figure()
    fig_r.add_trace(go.Scatterpolar(
        r=r2s+[r2s[0]], theta=cats+[cats[0]],
        fill="toself", fillcolor="rgba(79,255,176,.12)",
        line=dict(color="#4fffb0",width=2), name="R² Score",
    ))
    fig_r.update_layout(
        polar=dict(bgcolor="#1e2330",
                   radialaxis=dict(visible=True,range=[0,1],
                                   tickfont=dict(color="#7a8099",size=9),gridcolor="#2a3040"),
                   angularaxis=dict(tickfont=dict(color="#e8eaf0",size=10),
                                    gridcolor="#2a3040",linecolor="#2a3040")),
        paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf0", showlegend=False, height=380)
    st.plotly_chart(fig_r, use_container_width=True)

    # MAE bar
    st.markdown("### 📉  MAE Comparison")
    fig_mae = go.Figure(go.Bar(
        x=[info["label"] for info in perf.values()],
        y=[info["mae"]   for info in perf.values()],
        marker_color=MODEL_COLOURS,
        text=[f"{info['mae']:.3f}" for info in perf.values()],
        textposition="outside", textfont=dict(color="#e8eaf0"),
    ))
    fig_mae.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#161a23",
                          font_color="#e8eaf0", height=320,
                          yaxis=dict(title="Mean Absolute Error",gridcolor="#1e2330"),
                          xaxis=dict(gridcolor="#1e2330"))
    st.plotly_chart(fig_mae, use_container_width=True)

    st.markdown("""
    <div class='info-box'>
        <b>Training details:</b> RandomForestRegressor — 200 trees, max depth 12,
        min samples per leaf 3, random state 42. 80/20 train-test split.
        All models cached with <code>@st.cache_resource</code> — trains only once per session.
    </div>""", unsafe_allow_html=True)
