
import json
import pickle
from pathlib import Path
 
import numpy as np
import pandas as pd
import streamlit as st
 
st.set_page_config(page_title="INDIAN HEALTH RISK ASSESSMENT", page_icon="🌫️", layout="wide")
 
APP_DIR = Path(__file__).parent
# Use ./data if it exists, otherwise look for the files next to app.py
DATA_DIR = APP_DIR / "data" if (APP_DIR / "data").is_dir() else APP_DIR
RISK_ORDER = ["LOW", "MODERATE", "HIGH", "CRITICAL"]
RISK_LABEL = {"LOW": "✅ LOW", "MODERATE": "🟡 MODERATE", "HIGH": "🟠 HIGH", "CRITICAL": "🚨 CRITICAL"}
UNIT = "deaths per 100,000 (model estimate)"
 
GUIDANCE = {
    "LOW": {
        "vulnerable": ["General population safe"],
        "actions": ["Outdoor activities are safe", "No air quality restrictions"],
    },
    "MODERATE": {
        "vulnerable": ["Children", "Elderly", "People with respiratory conditions"],
        "actions": [
            "Vulnerable groups should limit prolonged outdoor activity",
            "Use N95 masks for extended outdoor exposure",
            "Monitor symptoms of respiratory distress",
            "Keep inhalers and medications within reach",
        ],
    },
    "HIGH": {
        "vulnerable": ["Asthma patients", "Cardiac patients", "People with COPD"],
        "actions": [
            "Vulnerable groups should avoid outdoor activity",
            "Wear N95/N99 masks for essential outdoor exposure",
            "Use air purifiers indoors",
            "Avoid strenuous physical activity",
            "Hospitals should prepare for vulnerable patients",
        ],
    },
    "CRITICAL": {
        "vulnerable": ["Everyone, especially vulnerable groups"],
        "actions": [
            "Stay indoors and keep windows and doors closed",
            "Use air purifiers with HEPA filters",
            "Raise hospital alert level",
            "Put emergency medical services on standby",
            "Contact a healthcare provider if symptoms appear",
        ],
    },
}
 
 
# --------------------------------------------------------------------------- loading
def _need(name: str) -> Path:
    path = DATA_DIR / name
    if not path.exists():
        st.error(f"Missing file: `{name}`. Looked in: `{DATA_DIR}`. "
                 "Put it in that folder (or in a `data` folder next to app.py).")
        st.stop()
    return path
 
 
@st.cache_resource
def load_models():
    def _load(name):
        with open(_need(name), "rb") as f:
            return pickle.load(f)  # only unpickle files you created yourself
 
    return _load("model_random_forest.pkl"), _load("model_gradient_boosting.pkl"), _load("scaler.pkl")
 
 
@st.cache_data
def load_predictions():
    """Rebuild the same features as risk.py / predictions.py and score every state-day."""
    rf, gb, scaler = load_models()
    cols = list(scaler.feature_names_in_)
 
    df = pd.read_csv(_need("01_daily_aqi.csv"), parse_dates=["Date"])
    df = df.sort_values(["State", "Date"]).reset_index(drop=True)
    df["Year"] = df["Date"].dt.year
    for c in ["PM2_5", "PM10", "NO2"]:
        df[f"{c}_7d"] = df.groupby("State")[c].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["PM_ratio"] = df["PM2_5"] / df["PM10"].replace(0, np.nan)
    df["Temp_Humidity"] = df["Temp"] * df["Humidity"] / 100
 
    df = df.dropna(subset=cols).reset_index(drop=True)
    X = scaler.transform(df[cols])
    df["Burden_RF"] = rf.predict(X)
    df["Burden_GB"] = gb.predict(X)
    df["Burden"] = (df["Burden_RF"] + df["Burden_GB"]) / 2
    return df
 
 
@st.cache_resource
def load_rag():
    """Small in-memory retriever over the paper library (10 papers, so no FAISS needed)."""
    with open(_need("medical_papers_db.json")) as f:
        papers = json.load(f)
    texts = [f"{p['title']}. {p['abstract']}. Keywords: {', '.join(p['keywords'])}" for p in papers]
 
    try:
        from sentence_transformers import SentenceTransformer
 
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        emb = np.asarray(model.encode(texts), dtype="float32")
 
        def embed(q):
            return np.asarray(model.encode([q]), dtype="float32")
 
        backend = "sentence-transformers (all-MiniLM-L6-v2)"
    except Exception:
        from sklearn.feature_extraction.text import TfidfVectorizer
 
        vec = TfidfVectorizer(stop_words="english").fit(texts)
        emb = vec.transform(texts).toarray().astype("float32")
 
        def embed(q):
            return vec.transform([q]).toarray().astype("float32")
 
        backend = "TF-IDF keyword matching (install sentence-transformers for semantic search)"
    return papers, emb, embed, backend
 
 
def retrieve(query: str, top_k: int):
    papers, emb, embed, _ = load_rag()
    dist = np.linalg.norm(emb - embed(query), axis=1)  # same L2 distance FAISS IndexFlatL2 uses
    order = np.argsort(dist)[:top_k]
    return [(papers[i], float(1 / (1 + dist[i]))) for i in order]
 
 
# --------------------------------------------------------------------------- helpers
def add_risk(frame: pd.DataFrame, col: str, th) -> pd.DataFrame:
    frame = frame.copy()
    frame["Risk"] = pd.cut(frame[col], [-np.inf, *th, np.inf], labels=RISK_ORDER, right=False)
    return frame
 
 
def risk_of(value: float, th) -> str:
    return RISK_ORDER[int(np.searchsorted(th, value, side="right"))]
 
 
def show_guidance(level: str):
    g = GUIDANCE[level]
    st.markdown(f"**Most affected:** {', '.join(g['vulnerable'])}")
    for a in g["actions"]:
        st.markdown(f"- {a}")
 
 
# --------------------------------------------------------------------------- app
st.title("INDIAN HEALTH RISK ASSESSMENT")
st.caption(
    "Predictions come from models trained on state-level pollution and IHME-GBD mortality data. "
    "They are for exploration and planning, not medical advice."
)
 
df_all = load_predictions()
rf_model, gb_model, scaler = load_models()
FEATURES = list(scaler.feature_names_in_)
 
with st.sidebar:
    st.header("Risk thresholds")
    st.caption(f"Burden is in {UNIT}. Set where each level starts.")
    t1 = st.number_input("MODERATE starts at", value=10.0, step=1.0)
    t2 = st.number_input("HIGH starts at", value=20.0, step=1.0)
    t3 = st.number_input("CRITICAL starts at", value=30.0, step=1.0)
    if not t1 < t2 < t3:
        st.error("Thresholds must increase: MODERATE < HIGH < CRITICAL.")
        st.stop()
    TH = [t1, t2, t3]
    st.divider()
    st.caption(
        f"Data: {df_all['Date'].min().date()} to {df_all['Date'].max().date()}  \n"
        f"States: {df_all['State'].nunique()}  \n"
        f"Rows scored: {len(df_all):,}"
    )
 
tab_over, tab_state, tab_whatif, tab_evidence, tab_guide = st.tabs(
    ["State ranking", "State explorer", "What-if predictor", "Clinical evidence", "Guidance"]
)
 
# ---- State ranking
with tab_over:
    years = sorted(df_all["Year"].unique(), reverse=True)
    c1, c2 = st.columns(2)
    year = c1.selectbox("Year", years)
    top_n = c2.slider("States to show", 5, 30, 10)
 
    ys = (
        df_all[df_all["Year"] == year]
        .groupby("State")[["PM2_5", "PM10", "NO2", "Burden_RF", "Burden_GB", "Burden"]]
        .mean()
        .reset_index()
    )
    ys = add_risk(ys, "Burden", TH)
 
    share_critical = (ys["Risk"] == "CRITICAL").mean()
    if share_critical > 0.9:
        st.warning(
            f"Almost every state is CRITICAL. Predicted burden is around {ys['Burden'].median():.0f} "
            f"{UNIT}, far above the current thresholds. Adjust the thresholds in the sidebar "
            "so the levels separate states meaningfully."
        )
 
    top = ys.nlargest(top_n, "Burden")
    st.subheader(f"Top {len(top)} states by predicted health burden, {year}")
    st.bar_chart(top.set_index("State")["Burden"])
    show = top.assign(Risk=top["Risk"].astype(str).map(RISK_LABEL)).rename(
        columns={"PM2_5": "Avg PM2.5", "PM10": "Avg PM10", "NO2": "Avg NO2", "Burden": "Predicted burden"}
    )
    st.dataframe(show[["State", "Avg PM2.5", "Avg PM10", "Avg NO2", "Predicted burden", "Risk"]].round(1),
                 hide_index=True)
 
    st.subheader("Risk distribution")
    dist = ys["Risk"].value_counts().reindex(RISK_ORDER, fill_value=0)
    cols = st.columns(4)
    for col, level in zip(cols, RISK_ORDER):
        col.metric(RISK_LABEL[level], f"{int(dist[level])} states")
 
# ---- State explorer
with tab_state:
    state = st.selectbox("State", sorted(df_all["State"].unique()))
    s = df_all[df_all["State"] == state]
    span = max(int((s["Date"].max() - s["Date"].min()).days), 31)
    days = st.slider("Days to show", 30, span, min(180, span))
    s = s[s["Date"] >= s["Date"].max() - pd.Timedelta(days=days)]
 
    last = s.iloc[-1]
    level = risk_of(last["Burden"], TH)
    m = st.columns(4)
    m[0].metric("Latest date", str(last["Date"].date()))
    m[1].metric("PM2.5 (µg/m³)", f"{last['PM2_5']:.1f}")
    m[2].metric("Predicted burden", f"{last['Burden']:.1f}")
    m[3].metric("Risk level", RISK_LABEL[level])
 
    st.subheader("PM2.5 and 7-day average")
    st.line_chart(s.set_index("Date")[["PM2_5", "PM2_5_7d"]])
    st.subheader("Predicted health burden")
    st.line_chart(s.set_index("Date")[["Burden_RF", "Burden_GB", "Burden"]])
 
# ---- What-if predictor
with tab_whatif:
    st.write("Enter pollution and weather values to see the model's prediction.")
    a, b, c = st.columns(3)
    pm25 = a.slider("PM2.5 (µg/m³)", 0.0, 500.0, 60.0)
    pm10 = a.slider("PM10 (µg/m³)", 1.0, 800.0, 120.0)
    no2 = b.slider("NO2 (µg/m³)", 0.0, 200.0, 30.0)
    temp = b.slider("Temperature (°C)", -5.0, 50.0, 25.0)
    hum = c.slider("Humidity (%)", 0.0, 100.0, 50.0)
    wind = c.slider("Wind speed (km/h)", 0.0, 40.0, 8.0)
 
    same = st.checkbox("Assume the last 7 days were the same as today", value=True)
    if same:
        pm25_7, pm10_7, no2_7 = pm25, pm10, no2
    else:
        d1, d2, d3 = st.columns(3)
        pm25_7 = d1.number_input("PM2.5, 7-day avg", 0.0, 500.0, pm25)
        pm10_7 = d2.number_input("PM10, 7-day avg", 1.0, 800.0, pm10)
        no2_7 = d3.number_input("NO2, 7-day avg", 0.0, 200.0, no2)
 
    feats = {
        "PM2_5": pm25, "PM10": pm10, "NO2": no2, "Temp": temp, "Humidity": hum, "Wind_Speed": wind,
        "PM2_5_7d": pm25_7, "PM10_7d": pm10_7, "NO2_7d": no2_7,
        "PM_ratio": pm25 / pm10, "Temp_Humidity": temp * hum / 100,
    }
    row = pd.DataFrame([[feats[f] for f in FEATURES]], columns=FEATURES)
    xs = scaler.transform(row)
    p_rf, p_gb = float(rf_model.predict(xs)[0]), float(gb_model.predict(xs)[0])
    p = (p_rf + p_gb) / 2
    level = risk_of(p, TH)
 
    r = st.columns(4)
    r[0].metric("Model 1", f"{p_rf:.1f}")
    r[1].metric("Model 2", f"{p_gb:.1f}")
    r[2].metric("Ensemble", f"{p:.1f}")
    r[3].metric("Risk level", RISK_LABEL[level])
    st.caption(f"Burden is in {UNIT}.")
    show_guidance(level)
 
# ---- Clinical evidence
with tab_evidence:
    st.write("Find papers from the evidence library that match a patient or a state's air quality.")
    e1, e2, e3 = st.columns(3)
    ev_state = e1.selectbox("State", sorted(df_all["State"].unique()), key="ev_state")
    condition = e2.selectbox(
        "Condition or group",
        ["respiratory", "asthma", "COPD", "cardiac", "stroke", "children", "elderly"],
    )
    k = e3.slider("Papers to show", 1, 5, 3)
 
    latest = df_all[df_all["State"] == ev_state].iloc[-1]
    default_q = (
        f"Patient with {condition} in {ev_state} AQI {latest['AQI']:.0f} PM2.5 {latest['PM2_5']:.0f}"
    )
    query = st.text_input("Search text (edit it if you like)", default_q)
 
    if query.strip():
        for paper, sim in retrieve(query, k):
            with st.expander(f"{paper['title']} ({paper['authors']}, {paper['year']})", expanded=True):
                st.write(paper["abstract"])
                st.caption(f"Similarity {sim:.2f} · DOI {paper['doi']} · Keywords: {', '.join(paper['keywords'])}")
    st.caption(f"Search method: {load_rag()[3]}")
    st.info("Check every citation against the original source before relying on it.")
 
# ---- Guidance
with tab_guide:
    for level in RISK_ORDER:
        with st.expander(RISK_LABEL[level], expanded=(level == "CRITICAL")):
            show_guidance(level)
 