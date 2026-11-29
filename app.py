import os
import base64
import datetime as dt

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Pakistan Flight Prediction", page_icon="✈️", layout="wide")

# ------------------------------------------------------------------
# Sky theme (CSS): plane photo as page background, frosted-glass panels
# ------------------------------------------------------------------
# Put your photo at assets/plane.png (next to app.py). It is shrunk automatically.
@st.cache_resource(show_spinner=False)
def _plane_image():
    try:
        import io
        from PIL import Image
        here = os.path.dirname(os.path.abspath(__file__))
        for name in ("plane.png", "plane.jpg", "plane.jpeg", "plane.webp"):
            path = os.path.join(here, name)
            if not os.path.exists(path):
                path = os.path.join(here, "assets", name)
            if os.path.exists(path):
                im = Image.open(path).convert("RGB")
                im.thumbnail((2600, 2600))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=90, optimize=True)
                uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                return uri, im.size[0], im.size[1]
    except Exception:
        pass
    return None

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700&family=Manrope:wght@400;500;600;700&display=swap');
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
div[data-testid="stDecoration"] {display: none;}
.stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp li {font-family: 'Manrope', 'Segoe UI', Arial, sans-serif;}
.stApp {background: linear-gradient(180deg, #0f4c9c 0%, #2a6fb8 35%, #5b9ad8 70%, #6aa6e0 100%);}

/* centred column; the plane photo sits behind it and scrolls with the page */
.block-container {padding-top: 1.5rem; max-width: 1200px; position: relative; isolation: isolate;}
.block-container::before {content: ""; position: absolute; z-index: -1; pointer-events: none;
    top: 1.5rem; left: 50%; transform: translateX(-50%); width: min(100vw, 1200px);
    background-size: 100% auto; background-position: center top; background-repeat: no-repeat;
    -webkit-mask-image: linear-gradient(to right, transparent 0%, #000 17%, #000 83%, transparent 100%), linear-gradient(to bottom, transparent 0%, #000 14%, #000 82%, transparent 100%);
    -webkit-mask-composite: source-in;
    mask-image: linear-gradient(to right, transparent 0%, #000 17%, #000 83%, transparent 100%), linear-gradient(to bottom, transparent 0%, #000 14%, #000 82%, transparent 100%);
    mask-composite: intersect;}

/* title on the sky, space left so the plane stays visible above the form */
.hero {background: none; border: 0; box-shadow: none; border-radius: 0; min-height: 0; display: block;
       padding: 26px 0 0; margin-bottom: max(24px, calc(min(100vw, 1200px) * .52 - 360px));}
.hero h1 {font-family: 'Sora', 'Segoe UI', sans-serif; margin: 0 0 10px; font-size: clamp(26px, 5.6vw, 38px);
          line-height: 1.15; color: #fff; font-weight: 700; max-width: 14em; text-shadow: 0 2px 14px rgba(5,30,70,.55);}
.hero p {margin: 0; color: #eaf4ff; font-size: 15px; line-height: 1.5; max-width: 30em; text-shadow: 0 1px 8px rgba(5,30,70,.55);}
.section {color: #fff; font-weight: 600; font-size: .95rem; margin: 22px 0 10px 2px; padding: 0; border: 0;
          text-shadow: 0 1px 8px rgba(5,30,70,.75);}
.section.soft {font-size: .82rem; opacity: .9;}

@media (max-width: 700px) {
  .block-container::before {top: 290px; opacity: .85;
    -webkit-mask-image: linear-gradient(to right, transparent 0%, #000 28%, #000 72%, transparent 100%), linear-gradient(to bottom, transparent 0%, #000 32%, #000 62%, transparent 100%);
    mask-image: linear-gradient(to right, transparent 0%, #000 28%, #000 72%, transparent 100%), linear-gradient(to bottom, transparent 0%, #000 32%, #000 62%, transparent 100%);}
  .hero {margin-bottom: max(84px, calc(100vw * .52 - 20px));}
}

/* inputs: frosted glass strips with white fields */
div[data-testid="stSelectbox"], div[data-testid="stDateInput"], div[data-testid="stTimeInput"],
div[data-testid="stTextInput"], div[data-testid="stNumberInput"] {
    background: rgba(255,255,255,.80); -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,.55); border-radius: 14px; padding: 12px 14px 12px;
    box-shadow: 0 10px 26px rgba(5,30,70,.22);}
[data-testid="stWidgetLabel"] p {color: #3f5f8a !important; font-size: 12px !important; font-weight: 600 !important;}
div[data-baseweb="input"], div[data-baseweb="select"] > div {background: #fff !important; border: 1px solid #b7d1ee !important;
    border-radius: 10px !important; box-shadow: none !important;}
div[data-baseweb="input"] input, div[data-baseweb="select"] input, div[data-baseweb="select"] div {
    color: #0e2a52 !important; -webkit-text-fill-color: #0e2a52;}
div[data-baseweb="select"] svg {fill: #3f5f8a !important;}
div[data-baseweb="input"] input::placeholder {color: #7f97b8 !important; -webkit-text-fill-color: #7f97b8;}
div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within {
    border-color: #1c6fd1 !important; box-shadow: 0 0 0 3px rgba(28,111,209,.25) !important;}

/* bigger input fields */
div[data-baseweb="input"], div[data-baseweb="select"] > div {min-height: 52px !important;}
div[data-baseweb="input"] input, div[data-baseweb="select"] div {font-size: 16px !important;}
[data-testid="stWidgetLabel"] p {font-size: 14px !important;}
div[data-baseweb="base-input"], div[data-baseweb="base-input"] input {background: #fff !important;}

/* weather tiles */
.chip {background: rgba(255,255,255,.80); -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
       border: 1px solid rgba(255,255,255,.55); border-radius: 12px; padding: 10px 6px; text-align: center;
       box-shadow: 0 8px 20px rgba(5,30,70,.20);}
.chip .v {font-family: 'Sora', 'Segoe UI', sans-serif; font-size: 1.25rem; font-weight: 700; color: #0d3a7a; line-height: 1.1;}
.chip .l {font-size: .75rem; font-weight: 600; color: #3f5f8a; margin-top: 3px;}
.note {color: #0f2b55; font-size: .8rem; font-weight: 600; line-height: 1.5;}

/* Predict button: orange, with a solid edge underneath */
.stButton {margin-top: 28px;}
.stButton>button {height: 46px; border-radius: 12px; font-weight: 700; font-size: 16px; padding: 0 1rem;
    background: #f26a2e; color: #fff; border: 0; box-shadow: 0 4px 0 #c24a15; transition: transform .08s ease, box-shadow .08s ease;}
.stButton>button p {color: #fff !important; font-weight: 700;}
.stButton>button:hover {background: #f77a42; color: #fff; border: 0;}
.stButton>button:focus:not(:active) {border: 0; color: #fff; box-shadow: 0 4px 0 #c24a15;}
.stButton>button:focus-visible {outline: 3px solid #ffd2b8; outline-offset: 2px;}
.stButton>button:active {transform: translateY(3px); box-shadow: 0 1px 0 #c24a15; background: #f26a2e;}

/* results: the strong part of the page */
.rcard {background: rgba(8,30,66,.86); -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
        border: 1px solid rgba(255,255,255,.28); border-radius: 16px; padding: 22px; height: 100%;
        box-shadow: 0 14px 34px rgba(5,25,60,.40);}
.rcard .q {color: #a9d0ff; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600;}
.rcard .m {color: #8fb4e0; font-size: .75rem; margin-bottom: 10px;}
.rcard .lab {font-family: 'Sora', 'Segoe UI', sans-serif; font-size: 1.5rem; font-weight: 700; margin: 6px 0 14px 0;}
.bar {background: rgba(255,255,255,.16); border-radius: 999px; height: 10px; overflow: hidden;}
.bar > div {height: 100%; border-radius: 999px;}
.pct {color: #e3eefc; font-size: .9rem; margin-top: 9px;}

/* explanations: quieter, see-through panels */
div[data-testid="stTabs"] {background: rgba(8,30,66,.55); -webkit-backdrop-filter: blur(10px); backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,.20); border-radius: 14px; padding: 8px 14px 14px;}
button[data-baseweb="tab"] p {color: #cfe3fa !important; font-size: .85rem !important;}
button[data-baseweb="tab"][aria-selected="true"] p {color: #fff !important;}
div[data-baseweb="tab-highlight"] {background: #7db8ff !important;}
.ai {background: rgba(8,30,66,.55); -webkit-backdrop-filter: blur(10px); backdrop-filter: blur(10px);
     border: 1px solid rgba(255,255,255,.20); border-radius: 14px; padding: 14px 20px;
     color: #e6f0fc; font-size: .9rem; line-height: 1.6;}
.ai, .ai p, .ai li, .ai strong, .ai td, .ai th {color: #e6f0fc !important; font-size: .9rem;}
.ai h1, .ai h2, .ai h3, .ai h4 {color: #fff !important; font-size: 1rem; margin: 12px 0 6px;}
</style>
""", unsafe_allow_html=True)

_plane = _plane_image()
if _plane:
    st.markdown(f"<style>.block-container::before {{background-image: url({_plane[0]}); aspect-ratio: {_plane[1]} / {_plane[2]};}}</style>",
                unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1> Flight Delay Prediction System </h1>
  <p>Will your flight leave late, get cancelled, or be disrupted? Pick your flight and find out.</p>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Load saved models (created by save_models_cell.py from the notebook)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def load_everything():
    import shap
    art = joblib.load("artifacts/models.joblib")
    meta = joblib.load("artifacts/meta.joblib")
    return art, meta, shap.TreeExplainer(art["model1"])

if not (os.path.exists("artifacts/models.joblib") and os.path.exists("artifacts/meta.joblib")):
    st.error("Model files not found. Run the save-models cell in your notebook and copy "
             "`models.joblib` and `meta.joblib` into the `artifacts` folder.")
    st.stop()

art, meta, explainer1 = load_everything()
encoder1, model1 = art["encoder1"], art["model1"]
preprocess2, model2 = art["preprocess2"], art["model2"]
preprocess3, model3 = art["preprocess3"], art["model3"]
cat_cols1, num_cols1 = art["cat_cols1"], art["num_cols1"]
neighbors_ref = meta["neighbors_ref"]

# ------------------------------------------------------------------
# Weather: Open-Meteo (free, no key)
# ------------------------------------------------------------------
COORDS = [
    (("karachi", "khi", "opkc"), 24.9065, 67.1608),
    (("lahore", "lhe", "opla"), 31.5216, 74.4036),
    (("islamabad", "isb", "opis", "rawalpindi"), 33.5607, 72.8495),
    (("peshawar", "pew", "opps"), 33.9939, 71.5146),
    (("quetta", "opqt"), 30.2514, 66.9378),
    (("multan", "mux", "opmt"), 30.2032, 71.4191),
    (("faisalabad", "lyp", "opfa"), 31.3650, 72.9948),
    (("sialkot", "skt", "opsk"), 32.5356, 74.3639),
    (("gwadar", "gwd", "opgd"), 25.2333, 62.3294),
    (("turbat", "tuk", "optu"), 25.9864, 63.0302),
    (("skardu", "kdu", "opsd"), 35.3355, 75.5360),
    (("gilgit", "opgt"), 35.9188, 74.3336),
    (("sukkur", "skz", "opsu"), 27.7220, 68.7918),
    (("hyderabad", "hdd"), 25.3181, 68.3661),
    (("bahawalpur", "bwp"), 29.3481, 71.7172),
]
VARS = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,cloud_cover"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"

def find_coords(name):
    n = str(name).lower()
    for tokens, lat, lon in COORDS:
        if any(t in n for t in tokens):
            return lat, lon
    return None

def _hourly(url, lat, lon, day, hour):
    r = requests.get(url, params=dict(latitude=lat, longitude=lon, hourly=VARS,
                     start_date=day.isoformat(), end_date=day.isoformat(),
                     timezone="Asia/Karachi"), timeout=20)
    r.raise_for_status()
    h = r.json()["hourly"]
    v = {k: h[k][hour] for k in VARS.split(",")}
    if any(x is None for x in v.values()):
        raise ValueError("no data for this date/hour")
    return v

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_weather(lat, lon, date_iso, hour):
    d = dt.date.fromisoformat(date_iso)
    today = dt.date.today()
    if d > today + dt.timedelta(days=15):
        vals = []
        for yrs in (1, 2, 3):
            try:
                past = d.replace(year=d.year - yrs)
            except ValueError:
                past = d.replace(year=d.year - yrs, day=28)
            vals.append(_hourly(ARCHIVE, lat, lon, past, hour))
        v = {k: sum(x[k] for x in vals) / len(vals) for k in vals[0]}
        return v, "Typical weather for this date (average of the last 3 years) — beyond the 16-day forecast."
    if d < today - dt.timedelta(days=7):
        return _hourly(ARCHIVE, lat, lon, d, hour), "Recorded weather."
    return _hourly(FORECAST, lat, lon, d, hour), "Live forecast."

# ------------------------------------------------------------------
# Explanations (same logic as the notebook)
# ------------------------------------------------------------------
def explain_q1(x):
    sv = explainer1.shap_values(x)
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 2:
        sv = sv[0]
    df = pd.DataFrame({"Feature": cat_cols1 + num_cols1, "SHAP Impact": sv})
    df["Abs"] = df["SHAP Impact"].abs()
    return df.sort_values("Abs", ascending=False).head(10).drop(columns="Abs")

def explain_q2(x):
    arr = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
    df = pd.DataFrame({"Feature": preprocess2.get_feature_names_out(),
                       "Contribution": arr * model2.coef_[0]})
    df["Abs"] = df["Contribution"].abs()
    return df.sort_values("Abs", ascending=False).head(10).drop(columns="Abs")

def explain_q3(x):
    dist, idx = model3.kneighbors(x, n_neighbors=5)
    nb = neighbors_ref.iloc[idx[0]].copy()
    nb["Distance"] = dist[0].round(3)
    nb["Actual Outcome"] = nb["Disrupted"].map({0: "Smooth", 1: "Disrupted"})
    return nb.drop(columns="Disrupted").reset_index(drop=True)

# ------------------------------------------------------------------
# Groq: written summary only (not used for weather)
# ------------------------------------------------------------------
def groq_summary(flight, p, e1, e2, e3):
    key = None
    try:
        key = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    key = key or os.getenv("GROQ_API_KEY")
    if not key:
        return "Groq API key not found. Add GROQ_API_KEY in `.streamlit/secrets.toml` (or the Streamlit Cloud secrets)."
    prompt = f"""You are an expert Explainable AI flight prediction analyst.
IMPORTANT DEFINITIONS:
- "Delay" means the flight DEPARTS 15 or more minutes after its scheduled departure time. It is NOT an arrival delay.
- "Disruption" means the flight is cancelled OR departs 15+ minutes late.
- Each probability below is the probability of the POSITIVE class (delayed / cancelled / disrupted). A flight is predicted positive only if that probability is above 50%.
FLIGHT: {flight}
Q1 XGBoost delay: {'DELAYED' if p['p1'] else 'NOT DELAYED'} (delay probability {p['pr1']*100:.1f}%)
SHAP:\n{e1.to_string(index=False)}
Q2 Logistic Regression cancellation: {'CANCELLED' if p['p2'] else 'NOT CANCELLED'} (cancellation probability {p['pr2']*100:.1f}%)
Contributions:\n{e2.to_string(index=False)}
Q3 KNN disruption: {'DISRUPTED' if p['p3'] else 'SMOOTH'} (disruption probability {p['pr3']*100:.1f}%)
Nearest historical flights (count them carefully):\n{e3.to_string(index=False)}
Task: explain each prediction, the most influential features, why the models may disagree, an overall risk assessment, and limitations.
Rules: do not invent information; correlation is not causation; predictions are not actual flight statuses; use simple professional language; keep it under 450 words and finish every sentence."""
    try:
        r = requests.post("https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": "openai/gpt-oss-120b",
                  "messages": [{"role": "system", "content": "You are an expert Explainable AI flight prediction analyst."},
                               {"role": "user", "content": prompt}],
                  "temperature": 0.3, "max_completion_tokens": 3500}, timeout=90)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Groq API error: {e}"

# ------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------
st.markdown('<div class="section">Flight details</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
departure = c1.selectbox("Departure airport", meta["airports"])
destination = c2.selectbox("Destination", meta["destinations"])
AIRLINE_NAMES = {
    "3L": "Air Arabia Abu Dhabi", "6Q": "Cham Wings",
    "9P": "Fly Jinnah", "BA": "British Airways",
    "BRU": "Belavia",
    "CA": "Air China", "CZ": "China Southern",
    "D7": "AirAsia X", "DV": "SCAT Airlines", "EK": "Emirates", "ER": "Serene Air",
    "ET": "Ethiopian Airlines", "EY": "Etihad Airways", "F3": "flyadeal",
    "FG": "Ariana Afghan Airlines", "FZ": "flydubai", "G9": "Air Arabia",
    "GF": "Gulf Air", "HY": "Uzbekistan Airways", "IA": "Iraqi Airways",
    "IF": "Fly Baghdad", "IR": "Iran Air", "J2": "Azerbaijan Airlines",
    "J9": "Jazeera Airways", "KA": "Aero Nomad", "KU": "Kuwait Airways",
    "O3": "SF Airlines", "OD": "Batik Air Malaysia",
    "OV": "SalamAir", "PA": "Airblue",
    "PC": "Pegasus Airlines", "PF": "AirSial", "PK": "Pakistan International Airlines",
    "QR": "Qatar Airways", "QS": "Smartwings", "RQ": "Kam Air",
    "SV": "Saudia", "SZ": "Somon Air", "TG": "Thai Airways", "TK": "Turkish Airlines",
    "UL": "SriLankan Airlines", "W5": "Mahan Air", "WY": "Oman Air", "XY": "flynas",
}

def airline_label(code):
    name = AIRLINE_NAMES.get(code)
    return f"{name} ({code})" if name else f"Other airline ({code})"

ALIAS = {"ANK": "KA", "SMR": "SZ", "CSS234": "O3"}
airline_codes = sorted({ALIAS.get(c, c) for c in meta["airlines"]},
                       key=lambda c: (c not in AIRLINE_NAMES, airline_label(c).lower()))
airline = c3.selectbox("Airline", airline_codes, format_func=airline_label)
c4, c5, c6 = st.columns(3)
date = c4.date_input("Flight date", dt.date.today())
sched = c5.time_input("Scheduled time", dt.time(12, 0), step=300)
hour, minute = sched.hour, sched.minute
flight_no = ""

# ------------------------------------------------------------------
# Weather (automatic)
# ------------------------------------------------------------------
st.markdown('<div class="section">Weather at departure airport (automatic)</div>', unsafe_allow_html=True)
weather, wnote, wok = None, "", False
coords = find_coords(departure)
if coords is None:
    wnote = f"No coordinates known for '{departure}'."
else:
    try:
        weather, wnote = fetch_weather(coords[0], coords[1], date.isoformat(), hour)
        wok = True
    except Exception as e:
        wnote = f"Could not fetch weather ({e})."

if not wok:
    st.warning(wnote + " Enter the weather manually:")
    m = st.columns(5)
    weather = dict(
        temperature_2m=m[0].number_input("Temp (°C)", value=27.2),
        relative_humidity_2m=m[1].number_input("Humidity (%)", value=59.0),
        precipitation=m[2].number_input("Rain (mm)", value=0.0),
        wind_speed_10m=m[3].number_input("Wind (km/h)", value=8.5),
        cloud_cover=m[4].number_input("Cloud (%)", value=4.0))
else:
    chips = [("Temperature", f"{weather['temperature_2m']:.1f} °C"),
             ("Humidity", f"{weather['relative_humidity_2m']:.0f} %"),
             ("Rain", f"{weather['precipitation']:.1f} mm"),
             ("Wind", f"{weather['wind_speed_10m']:.1f} km/h"),
             ("Cloud", f"{weather['cloud_cover']:.0f} %")]
    cols = st.columns(5)
    for col, (l, v) in zip(cols, chips):
        col.markdown(f'<div class="chip"><div class="v">{v}</div><div class="l">{l}</div></div>', unsafe_allow_html=True)
    if "beyond the 16-day forecast" in wnote:
        st.markdown('<div class="note">ℹ️ Beyond the 16-day forecast.</div>', unsafe_allow_html=True)

use_ai = True
go = st.button("Predict flight status", use_container_width=True)

# ------------------------------------------------------------------
# Prediction
# ------------------------------------------------------------------
def risk_color(p, lo, hi):
    return "#38e1c6" if p < lo else ("#ffb347" if p < hi else "#ff4d8d")

def result_card(question, model, label, prob, lo, hi):
    col = risk_color(prob, lo, hi)
    return f"""<div class="rcard"><div class="q">{question}</div><div class="m">{model}</div>
    <div class="lab" style="color:{col}">{label}</div>
    <div class="bar"><div style="width:{max(prob*100,2):.1f}%;background:{col}"></div></div>
    <div class="pct">{prob*100:.1f}% chance</div></div>"""

if go:
    ts = pd.Timestamp(date)
    day, month, dow = ts.day, ts.month, ts.dayofweek
    wknd = int(dow >= 5)
    route = f"{departure} > {destination}"
    w = weather

    in1 = pd.DataFrame([{"Departure Airport": departure, "Destination": destination, "Airline": airline,
                         "Hour": hour, "DayOfWeek": dow, "Month": month, "Day": day,
                         "Minute": minute, "IsWeekend": wknd}])
    x1 = np.concatenate([encoder1.transform(in1[cat_cols1]), in1[num_cols1].to_numpy()], axis=1)
    p1, pr1 = int(model1.predict(x1)[0]), float(model1.predict_proba(x1)[0][1])

    in2 = pd.DataFrame([{"Departure Airport": departure, "Destination": destination, "Airline": airline,
                         "Route": route, "Hour_cat": str(hour), "Month_cat": str(month),
                         "Day_cat": str(day), "DayOfWeek_cat": str(dow), "Date": ts.strftime("%Y-%m-%d"),
                         "Minute": minute, "IsWeekend": wknd,
                         "temperature_2m": w["temperature_2m"], "relative_humidity_2m": w["relative_humidity_2m"],
                         "precipitation": w["precipitation"], "wind_speed_10m": w["wind_speed_10m"],
                         "cloud_cover": w["cloud_cover"]}])
    x2 = preprocess2.transform(in2)
    p2, pr2 = int(model2.predict(x2)[0]), float(model2.predict_proba(x2)[0][1])

    in3 = pd.DataFrame([{"Departure Airport": departure, "Destination": destination, "Airline": airline,
                         "Hour_cat": str(hour), "Month_cat": str(month), "Day_cat": str(day),
                         "Minute": minute, "IsWeekend": wknd,
                         "DayOfWeek_sin": np.sin(2 * np.pi * dow / 7),
                         "DayOfWeek_cos": np.cos(2 * np.pi * dow / 7)}])
    x3 = preprocess3.transform(in3)
    p3, pr3 = int(model3.predict(x3)[0]), float(model3.predict_proba(x3)[0][1])

    st.markdown('<div class="section">Results</div>', unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3)
    r1.markdown(result_card("Departs 15+ min late?", "XGBoost", "DELAYED" if p1 else "ON TIME", pr1, .5, .75), unsafe_allow_html=True)
    r2.markdown(result_card("Cancelled?", "Logistic Regression", "CANCELLED" if p2 else "NOT CANCELLED", pr2, .10, .30), unsafe_allow_html=True)
    r3.markdown(result_card("Disrupted?", "KNN", "DISRUPTED" if p3 else "SMOOTH", pr3, .5, .75), unsafe_allow_html=True)

    e1, e2, e3 = explain_q1(x1), explain_q2(x2), explain_q3(x3)
    st.markdown('<div class="section soft">Why these predictions?</div>', unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["XGBoost – SHAP", "Logistic Regression – contributions", "KNN – similar past flights"])
    t1.dataframe(e1, use_container_width=True, hide_index=True)
    t2.dataframe(e2, use_container_width=True, hide_index=True)
    t3.dataframe(e3, use_container_width=True, hide_index=True)

    if use_ai:
        st.markdown('<div class="section soft">AI analysis</div>', unsafe_allow_html=True)
        flight = dict(flight_number=flight_no or "N/A", departure=departure, destination=destination,
                      airline=airline, date=str(date), scheduled_time=f"{hour:02d}:{minute:02d}",
                      weather={k: round(float(v), 1) for k, v in w.items()}, weather_source=wnote)
        with st.spinner("Writing explanation..."):
            text = groq_summary(flight, dict(p1=p1, p2=p2, p3=p3, pr1=pr1, pr2=pr2, pr3=pr3), e1, e2, e3)
        st.markdown('<div class="ai">\n\n' + text + '\n\n</div>', unsafe_allow_html=True)

st.markdown('<div class="note" style="margin-top:28px">Predictions are statistical estimates from historical data, '
            'not actual flight statuses. Only departure-side outcomes are modelled.</div>', unsafe_allow_html=True)
