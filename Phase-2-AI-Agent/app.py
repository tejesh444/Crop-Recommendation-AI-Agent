import os
from datetime import datetime, date

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Crop Recommendation AI Agent", page_icon="🌱", layout="wide")

MODEL_PATH = "crop_recommendation_model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODER_PATH = "label_encoder.pkl"
CULTIVATION_CSV = "cultivation_records.csv"
HISTORY_CSV = "prediction_history.csv"
FEATURE_ORDER = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
CULTIVATION_COLUMNS = ["Farmer Name", "Location", "Date", "N", "P", "K", "Temperature",
                        "Humidity", "pH", "Rainfall", "Recommended Crop", "Confidence", "Notes"]
HISTORY_COLUMNS = ["Date", "N", "P", "K", "Temperature", "Humidity", "pH", "Rainfall",
                    "Predicted Crop", "Confidence", "Weather Status", "Soil Score"]

# ============================================================
# RULE-BASED FARMING ADVISORY KNOWLEDGE BASE (no paid API)
# ============================================================
CROP_INFO = {
    "rice": {"season": "Kharif (June-July, monsoon onset)", "irrigation": "Standing water 3-5 cm for most of the growth period; high water need.",
              "fertilizer": "NPK 100:50:50 kg/ha; apply urea in 2-3 splits.", "soil_prep": "Puddle and level the field; clayey/loamy soil with good water retention.",
              "harvest": "110-150 days; harvest when 80% of grains turn golden.", "diseases": "Blast, bacterial leaf blight, sheath blight.",
              "prevention": "Certified seed, fungicide seed treatment, proper spacing.", "organic": "FYM/compost, green manuring with dhaincha, Azospirillum.",
              "market": "Sell via local mandi or FCI procurement at MSP."},
    "maize": {"season": "Kharif (Jun-Jul) or Rabi (Oct-Nov)", "irrigation": "Moderate; irrigate at knee-high, tasseling and grain-filling stages.",
              "fertilizer": "NPK 120:60:40 kg/ha, N in split doses.", "soil_prep": "Deep ploughing + 2 harrowings; well-drained loam.",
              "harvest": "90-120 days; harvest when husk is dry and grains hard.", "diseases": "Leaf blight, downy mildew, stalk rot.",
              "prevention": "Crop rotation, resistant hybrids, timely sowing.", "organic": "Compost/FYM 8-10 t/ha, Trichoderma seed treatment.",
              "market": "Sell to feed/starch industries or local mandi."},
    "chickpea": {"season": "Rabi (Oct-Nov)", "irrigation": "Low; 1-2 irrigations at pre-flowering and pod stage.",
              "fertilizer": "N 20 kg/ha basal, P 40-60 kg/ha, Rhizobium inoculation.", "soil_prep": "Well-drained sandy loam to clay loam.",
              "harvest": "90-120 days; harvest when pods rattle and plants turn brown.", "diseases": "Fusarium wilt, Ascochyta blight.",
              "prevention": "Resistant varieties, Trichoderma seed treatment.", "organic": "Rhizobium + PSB, FYM 5 t/ha.",
              "market": "Sell to dal millers or local mandi; check chana MSP."},
    "kidneybeans": {"season": "Kharif (Jun-Jul)", "irrigation": "Moderate; irrigate at flowering and pod formation.",
              "fertilizer": "NPK 20:60:40 kg/ha with Rhizobium.", "soil_prep": "Well-drained loamy soil, fine seedbed.",
              "harvest": "90-120 days; harvest when pods dry and rattle.", "diseases": "Anthracnose, bean mosaic virus, rust.",
              "prevention": "Disease-free seed, crop rotation.", "organic": "Compost 5-8 t/ha, biofertilizer inoculation.",
              "market": "Local mandi, pulses traders, direct retail."},
    "pigeonpeas": {"season": "Kharif (Jun-Jul)", "irrigation": "Drought tolerant; 1-2 irrigations at flowering/pod stage.",
              "fertilizer": "N 25 kg/ha, P 50 kg/ha, Rhizobium treatment.", "soil_prep": "Deep well-drained soil; ridges in heavy soils.",
              "harvest": "150-180 days; harvest when pods turn brown.", "diseases": "Fusarium wilt, sterility mosaic, pod borer.",
              "prevention": "Resistant varieties, pheromone traps.", "organic": "FYM 5 t/ha, neem spray for pod borer.",
              "market": "Sell to dal mills; check tur/arhar MSP."},
    "mothbeans": {"season": "Kharif (July), arid regions", "irrigation": "Very low; rainfed, highly drought tolerant.",
              "fertilizer": "Minimal - 10-15 kg N, 20 kg P2O5/ha.", "soil_prep": "Light ploughing; sandy soils ideal.",
              "harvest": "60-90 days; harvest when pods brown and dry.", "diseases": "Yellow mosaic virus, powdery mildew.",
              "prevention": "Tolerant varieties, avoid dense sowing.", "organic": "FYM 2-3 t/ha, biofertilizer treatment.",
              "market": "Local mandi or fodder/feed use."},
    "mungbean": {"season": "Summer (Mar-Apr) or pre-monsoon (June)", "irrigation": "Low-moderate; light irrigation at flowering/pod-fill.",
              "fertilizer": "N 20 kg/ha, P 40 kg/ha, Rhizobium treatment.", "soil_prep": "Well-drained loam, fine tilth.",
              "harvest": "60-75 days; harvest in 2-3 pickings.", "diseases": "Yellow mosaic virus, cercospora leaf spot.",
              "prevention": "Resistant varieties, whitefly control.", "organic": "Rhizobium + PSB, FYM 5 t/ha.",
              "market": "High demand for sprouting/dal - sell to local traders."},
    "blackgram": {"season": "Kharif (Jun-Jul) or summer (Mar-Apr)", "irrigation": "Low-moderate; irrigate at flowering/pod stage.",
              "fertilizer": "N 20 kg/ha, P 40 kg/ha, Rhizobium inoculation.", "soil_prep": "Well-drained loam to clay loam.",
              "harvest": "70-90 days; harvest when 80% pods turn black/brown.", "diseases": "Yellow mosaic virus, powdery mildew.",
              "prevention": "Resistant varieties, whitefly vector control.", "organic": "Biofertilizer treatment, FYM 5 t/ha.",
              "market": "Local mandi, dal millers, retail as urad dal."},
    "lentil": {"season": "Rabi (Oct-Nov)", "irrigation": "Low; 1 irrigation at pre-flowering if needed.",
              "fertilizer": "N 20 kg/ha, P 40 kg/ha, Rhizobium inoculation.", "soil_prep": "Well-drained loam soil.",
              "harvest": "100-130 days; harvest when pods brown and leaves shed.", "diseases": "Rust, wilt, ascochyta blight.",
              "prevention": "Resistant varieties, seed treatment.", "organic": "Rhizobium + PSB, FYM 5 t/ha.",
              "market": "Sell to dal mills; check masur MSP."},
    "pomegranate": {"season": "Plant Jan-Feb or Jun-Jul", "irrigation": "Moderate; drip preferred, mild stress improves quality.",
              "fertilizer": "NPK 625:250:250 g/plant/year, split doses.", "soil_prep": "Deep well-drained loam; pits 60x60x60 cm with FYM.",
              "harvest": "5-7 months after flower induction; harvest at glossy red/pink skin.", "diseases": "Bacterial blight, wilt, fruit borer.",
              "prevention": "Copper sprays, resistant rootstock.", "organic": "FYM/vermicompost, Trichoderma, neem cake.",
              "market": "Export markets or local mandi (Bhagwa variety premium)."},
    "mango": {"season": "Plant Jun-Jul; flowering Dec-Feb, harvest Apr-Jul", "irrigation": "Moderate; reduce before flowering.",
              "fertilizer": "~1kg N, 0.5kg P, 1kg K per mature tree/year.", "soil_prep": "Deep well-drained loam; pits 1x1x1 m with FYM.",
              "harvest": "100-120 days after fruit set; harvest at colour-break stage.", "diseases": "Anthracnose, powdery mildew, malformation.",
              "prevention": "Fungicide at flowering, remove malformed panicles.", "organic": "FYM/vermicompost, neem oil for hopper.",
              "market": "Export or local mandi (Alphonso/Kesar premium)."},
    "grapes": {"season": "Pruning Oct, harvest Feb-Apr", "irrigation": "Regular drip; deficit irrigation before harvest improves sugar.",
              "fertilizer": "~700-900 g N/vine/year for mature vines.", "soil_prep": "Deep loam, pH 6.5-7.5, trellis system.",
              "harvest": "90-120 days after pruning; harvest at desired Brix level.", "diseases": "Downy mildew, powdery mildew, anthracnose.",
              "prevention": "Canopy ventilation, timely fungicide sprays.", "organic": "Compost/FYM, Trichoderma biofungicide.",
              "market": "Export (Thompson seedless) or wineries."},
    "watermelon": {"season": "Summer (Jan-Mar)", "irrigation": "High during fruiting, reduce near harvest.",
              "fertilizer": "NPK 100:50:50 kg/ha, extra potash for quality.", "soil_prep": "Sandy loam, raised beds.",
              "harvest": "80-100 days; harvest when tendril near fruit dries.", "diseases": "Fusarium wilt, anthracnose, downy mildew.",
              "prevention": "Crop rotation, resistant varieties.", "organic": "FYM 15-20 t/ha, neem cake.",
              "market": "Early/off-season entry fetches higher prices."},
    "muskmelon": {"season": "Summer (Jan-Feb)", "irrigation": "Moderate, frequent light irrigation, reduce before harvest.",
              "fertilizer": "NPK 80:50:50 kg/ha, extra potash for sweetness.", "soil_prep": "Sandy loam, raised beds.",
              "harvest": "70-90 days; harvest at characteristic aroma/colour.", "diseases": "Powdery mildew, downy mildew, fruit fly.",
              "prevention": "Fruit fly traps, resistant varieties.", "organic": "FYM/vermicompost, neem traps.",
              "market": "High summer demand; grading improves price."},
    "apple": {"season": "Plant Dec-Jan (dormant); flowering Mar-Apr, harvest Jul-Sep", "irrigation": "Moderate, avoid waterlogging.",
              "fertilizer": "~500-800 g N/tree/year, split doses.", "soil_prep": "Deep loam with good organic matter; needs chilling hours.",
              "harvest": "Harvest when firmness/colour matches variety.", "diseases": "Apple scab, powdery mildew, fire blight.",
              "prevention": "Resistant rootstocks, timely fungicide.", "organic": "Compost/FYM, sulfur-based sprays.",
              "market": "Cold-storage marketing extends selling window."},
    "orange": {"season": "Plant Jun-Jul (monsoon)", "irrigation": "Moderate, avoid stress during fruit development.",
              "fertilizer": "Balanced NPK increasing with tree age.", "soil_prep": "Well-drained loam, slightly acidic to neutral pH.",
              "harvest": "Harvest at full colour and sugar-acid ratio.", "diseases": "Citrus canker, gummosis, HLB.",
              "prevention": "Disease-free planting material, vector control.", "organic": "FYM/vermicompost, neem oil.",
              "market": "Juice industry contracts or local mandi."},
    "papaya": {"season": "Plant year-round in tropics; best Feb-Mar or Jun-Jul", "irrigation": "Regular moderate; avoid waterlogging.",
              "fertilizer": "NPK 250:250:500 g/plant/year, split doses.", "soil_prep": "Well-drained sandy loam, raised beds.",
              "harvest": "8-10 months after planting; harvest at slight yellow streaks.", "diseases": "Ring spot virus, powdery mildew, foot rot.",
              "prevention": "Virus-free planting material, aphid control.", "organic": "FYM/vermicompost, neem oil.",
              "market": "Continuous fruiting gives steady income."},
    "coconut": {"season": "Plant at monsoon onset (Jun-Jul)", "irrigation": "Regular in first 3 years; drought tolerant once mature.",
              "fertilizer": "NPK 500:320:1200 g/palm/year with organic manure.", "soil_prep": "Deep sandy loam; pits 1x1x1 m with topsoil+manure.",
              "harvest": "12-14 months after flowering; harvest every 45-60 days.", "diseases": "Bud rot, root wilt, leaf blight.",
              "prevention": "Field sanitation, pheromone traps.", "organic": "Green manuring, compost basins.",
              "market": "Value addition - oil, coir, copra."},
    "cotton": {"season": "Kharif (Apr-Jun)", "irrigation": "Moderate; critical at flowering and boll development.",
              "fertilizer": "NPK 100:50:50 kg/ha, split N.", "soil_prep": "Deep ploughing; black cotton or loamy soil.",
              "harvest": "150-180 days; harvest in 3-4 pickings.", "diseases": "Bollworm complex, wilt, leaf curl virus.",
              "prevention": "Bt hybrids, pheromone traps.", "organic": "Neem-based biopesticides, intercropping.",
              "market": "Sell to cotton corporation/ginning mills; check kapas MSP."},
    "jute": {"season": "Kharif (Mar-Apr)", "irrigation": "High; standing water needed for retting after harvest.",
              "fertilizer": "NPK 60:30:30 kg/ha, split N.", "soil_prep": "Well-drained alluvial loam.",
              "harvest": "100-120 days; harvest at flowering for best fibre.", "diseases": "Stem rot, root rot, yellow mite.",
              "prevention": "Crop rotation, proper drainage.", "organic": "FYM, biofertilizers.",
              "market": "Sell to jute mills or cooperatives; check MSP."},
    "coffee": {"season": "Plant at monsoon onset (Jun-Jul)", "irrigation": "Moderate; irrigate during dry spells before flowering.",
              "fertilizer": "NPK applied 3-4 times/year based on soil test.", "soil_prep": "Well-drained rich loam on hill slopes with shade trees.",
              "harvest": "7-9 months after flowering; selective picking of ripe cherries.", "diseases": "Leaf rust, berry borer, stem borer.",
              "prevention": "Shade regulation, resistant varieties.", "organic": "Composted pulp/mulch, shade-grown certification.",
              "market": "Coffee board auctions, export contracts."},
}

DEFAULT_INFO = {"season": "Depends on local agro-climatic zone; consult local agriculture office.",
              "irrigation": "Follow crop-specific irrigation schedule based on soil moisture.",
              "fertilizer": "Apply balanced NPK dose as per soil test.", "soil_prep": "Prepare a well-drained, weed-free seedbed.",
              "harvest": "Harvest at physiological maturity.", "diseases": "Consult local KVK for regional diseases.",
              "prevention": "Crop rotation and certified disease-free seed.", "organic": "FYM/compost and biofertilizers.",
              "market": "Check local mandi prices before selling."}


def get_crop_info(crop_name: str) -> dict:
    return CROP_INFO.get(crop_name.lower().strip(), DEFAULT_INFO)


# ============================================================
# LOAD MODEL ARTIFACTS (Phase 1, not retrained)
# ============================================================
@st.cache_resource(show_spinner="Loading trained model artifacts...")
def load_artifacts():
    missing = [p for p in (MODEL_PATH, SCALER_PATH, ENCODER_PATH) if not os.path.exists(p)]
    if missing:
        st.error("Missing Phase 1 artifact file(s): " + ", ".join(missing))
        st.stop()
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)  # loaded for reference; RF was trained on unscaled features
    label_encoder = joblib.load(ENCODER_PATH)
    return model, scaler, label_encoder


model, scaler, label_encoder = load_artifacts()


# ============================================================
# CSV HELPERS
# ============================================================
def _load_csv(path, columns):
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            for col in columns:
                if col not in df.columns:
                    df[col] = ""
            return df[columns]
        except Exception as e:
            st.warning(f"Could not read {path} ({e}). Starting fresh.")
            return pd.DataFrame(columns=columns)
    return pd.DataFrame(columns=columns)


def _save_csv(df, path):
    try:
        df.to_csv(path, index=False)
    except Exception as e:
        st.error(f"Failed to save {path}: {e}")


def load_cultivation_records():
    return _load_csv(CULTIVATION_CSV, CULTIVATION_COLUMNS)


def save_cultivation_records(df):
    _save_csv(df, CULTIVATION_CSV)


def load_prediction_history():
    return _load_csv(HISTORY_CSV, HISTORY_COLUMNS)


def save_prediction_history(df):
    _save_csv(df, HISTORY_CSV)


def append_row(df, row):
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


# ============================================================
# PREDICTION (with predict_proba + Top-3)
# ============================================================
def predict_crop_full(n, p, k, temperature, humidity, ph, rainfall):
    features = pd.DataFrame([[n, p, k, temperature, humidity, ph, rainfall]], columns=FEATURE_ORDER)
    probs = model.predict_proba(features)[0]
    classes = label_encoder.inverse_transform(model.classes_)
    order = np.argsort(probs)[::-1]
    top3 = [(classes[i], float(probs[i]) * 100) for i in order[:3]]
    best_crop, best_conf = top3[0]
    return best_crop, best_conf, top3


# ============================================================
# WEATHER SUITABILITY ANALYSIS
# ============================================================
def status_badge(status):
    colors = {"Good": "#22c55e", "Moderate": "#f59e0b", "Poor": "#ef4444"}
    color = colors.get(status, "#6b7280")
    return f'<span style="background-color:{color};color:white;padding:4px 12px;border-radius:12px;font-weight:600;font-size:0.85rem;">{status}</span>'


def analyze_weather(temperature, humidity, rainfall):
    if 18 <= temperature <= 32:
        temp_status = "Good"
    elif 10 <= temperature < 18 or 32 < temperature <= 40:
        temp_status = "Moderate"
    else:
        temp_status = "Poor"

    if 50 <= humidity <= 85:
        humidity_status = "Good"
    elif 30 <= humidity < 50 or 85 < humidity <= 95:
        humidity_status = "Moderate"
    else:
        humidity_status = "Poor"

    if 60 <= rainfall <= 200:
        rainfall_status = "Good"
    elif 20 <= rainfall < 60 or 200 < rainfall <= 260:
        rainfall_status = "Moderate"
    else:
        rainfall_status = "Poor"

    score_map = {"Good": 2, "Moderate": 1, "Poor": 0}
    total = score_map[temp_status] + score_map[humidity_status] + score_map[rainfall_status]
    overall = "Good" if total >= 5 else ("Moderate" if total >= 3 else "Poor")
    weather_score = round((total / 6) * 100, 1)

    return {"Temperature Status": temp_status, "Humidity Status": humidity_status,
            "Rainfall Status": rainfall_status, "Overall Suitability": overall,
            "Weather Score": weather_score}


# ============================================================
# SOIL HEALTH ANALYSIS (with overall score)
# ============================================================
def classify_level(value, low_thresh, high_thresh):
    if value < low_thresh:
        return "Low"
    elif value > high_thresh:
        return "High"
    return "Normal"


def analyze_soil(n, p, k, ph):
    n_level = classify_level(n, 40, 100)
    p_level = classify_level(p, 30, 80)
    k_level = classify_level(k, 30, 80)
    ph_level = "Low (Acidic)" if ph < 6.0 else ("High (Alkaline)" if ph > 7.5 else "Normal")

    suggestions = []
    if n_level == "Low":
        suggestions.append("Apply nitrogen-rich fertilizer (urea) or green manure to boost N.")
    elif n_level == "High":
        suggestions.append("Reduce nitrogen application; excess N can cause lodging and delay maturity.")
    if p_level == "Low":
        suggestions.append("Add phosphorus fertilizer (DAP/SSP) or rock phosphate.")
    elif p_level == "High":
        suggestions.append("Avoid further phosphorus application; excess P can lock out micronutrients.")
    if k_level == "Low":
        suggestions.append("Apply potash (MOP) to improve K levels for better fruit/grain quality.")
    elif k_level == "High":
        suggestions.append("Skip potash application this season; monitor before next dose.")
    if ph_level == "Low (Acidic)":
        suggestions.append("Apply agricultural lime to raise soil pH.")
    elif ph_level == "High (Alkaline)":
        suggestions.append("Apply gypsum or organic matter to gradually lower soil pH.")
    if not suggestions:
        suggestions.append("Soil nutrient levels look balanced. Maintain with periodic organic matter addition.")

    score_map = {"Normal": 25, "Low": 10, "High": 15}
    ph_score_map = {"Normal": 25, "Low (Acidic)": 10, "High (Alkaline)": 15}
    soil_score = score_map[n_level] + score_map[p_level] + score_map[k_level] + ph_score_map[ph_level]

    return {"Nitrogen (N) Level": n_level, "Phosphorus (P) Level": p_level,
            "Potassium (K) Level": k_level, "pH Level": ph_level,
            "suggestions": suggestions, "Soil Health Score": soil_score}


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.title("🌱 Navigation")
page = st.sidebar.radio("Go to", ["Home", "Crop Recommendation", "Cultivation Records",
                                    "Prediction History", "Dashboard", "About"], label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption("Random Forest model from Phase 1 + rule-based farming advisor. No paid API used.")


# ============================================================
# PAGE: HOME
# ============================================================
def page_home():
    st.title("🌱 Crop Recommendation AI Agent")
    st.subheader("An intelligent farming assistant for smarter crop decisions")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        This application recommends the **most suitable crop** for given soil
        nutrients and climate conditions, then acts as a **farming assistant**
        with sowing, irrigation, fertilizer, disease-prevention and market advice.

        ### 🔍 How it works
        1. Enter soil (N, P, K, pH) and climate (temperature, humidity, rainfall) values.
        2. The trained **Random Forest** model predicts crop probabilities.
        3. Top-3 crop recommendations with confidence scores are shown.
        4. A rule-based advisory, weather suitability, and soil health score are generated instantly - **no external API calls**.
        5. Save results to **Cultivation Records** and track your **Prediction History**.
        """)
    with col2:
        st.info("**Model:** Random Forest Classifier\n\n**Features:** N, P, K, Temperature, Humidity, pH, Rainfall\n\n**Predicts:** 22 crop classes")

    st.markdown("### 📊 Dataset Information")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total Records", "2200")
    d2.metric("Features", "7")
    d3.metric("Crop Classes", "22")
    d4.metric("Model", "Random Forest")

    st.markdown("### 🔄 Workflow")
    st.markdown("""""")


# ============================================================
# PAGE: CROP RECOMMENDATION
# ============================================================
def page_crop_recommendation():
    st.title("🌾 Crop Recommendation")
    st.write("Enter your soil and climate parameters to get an AI-powered crop recommendation.")

    with st.form("crop_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            n = st.number_input("Nitrogen (N)", min_value=0.0, max_value=140.0, value=50.0, step=1.0)
            temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0, step=0.5)
        with c2:
            p = st.number_input("Phosphorus (P)", min_value=0.0, max_value=145.0, value=50.0, step=1.0)
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=70.0, step=1.0)
        with c3:
            k = st.number_input("Potassium (K)", min_value=0.0, max_value=205.0, value=50.0, step=1.0)
            ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
        rainfall = st.slider("Rainfall (mm)", min_value=0.0, max_value=300.0, value=100.0, step=1.0)
        submitted = st.form_submit_button("🌱 Recommend Crop", use_container_width=True)

    if not submitted:
        return

    try:
        best_crop, best_conf, top3 = predict_crop_full(n, p, k, temperature, humidity, ph, rainfall)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return

    st.success(f"✅ Recommended Crop: **{best_crop.title()}**  (Confidence: {best_conf:.2f}%)")
    st.balloons()

    st.markdown("### 🏆 Top 3 Crop Recommendations")
    t1, t2, t3 = st.columns(3)
    medals = ["🥇", "🥈", "🥉"]
    for col, medal, (crop, conf) in zip([t1, t2, t3], medals, top3):
        with col:
            st.metric(f"{medal} {crop.title()}", f"{conf:.2f}%")

    weather_result = analyze_weather(temperature, humidity, rainfall)
    soil_result = analyze_soil(n, p, k, ph)

    # log prediction history
    history_df = load_prediction_history()
    history_df = append_row(history_df, {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "N": n, "P": p, "K": k, "Temperature": temperature, "Humidity": humidity,
        "pH": ph, "Rainfall": rainfall, "Predicted Crop": best_crop.title(),
        "Confidence": round(best_conf, 2), "Weather Status": weather_result["Overall Suitability"],
        "Soil Score": soil_result["Soil Health Score"],
    })
    save_prediction_history(history_df)
    st.session_state["last_prediction"] = (best_crop, best_conf, n, p, k, temperature, humidity, ph, rainfall)

    # AI Farming Assistant
    st.markdown("## 🤖 AI Farming Assistant")
    info = get_crop_info(best_crop)
    card_specs = [
        ("🗓️ Sowing Season", info["season"]), ("💧 Irrigation Advice", info["irrigation"]),
        ("🌿 Fertilizer Recommendation", info["fertilizer"]), ("🚜 Soil Preparation", info["soil_prep"]),
        ("🌾 Harvest Period", info["harvest"]), ("🦠 Common Diseases", info["diseases"]),
        ("🛡️ Disease Prevention", info["prevention"]), ("♻️ Organic Farming", info["organic"]),
        ("🏪 Market Suggestions", info["market"]),
    ]
    cols = st.columns(3)
    for idx, (title, content) in enumerate(card_specs):
        with cols[idx % 3]:
            st.markdown(f"""<div style="background-color:#f0fdf4;border:1px solid #bbf7d0;border-radius:10px;
                padding:14px;margin-bottom:14px;min-height:120px;">
                <div style="font-weight:700;margin-bottom:6px;">{title}</div>
                <div style="font-size:0.9rem;color:#374151;">{content}</div></div>""", unsafe_allow_html=True)

    # Weather Suitability Analysis
    st.markdown("## ☁️ Weather Suitability Analysis")
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        st.markdown("**Temperature**"); st.markdown(status_badge(weather_result["Temperature Status"]), unsafe_allow_html=True)
    with w2:
        st.markdown("**Humidity**"); st.markdown(status_badge(weather_result["Humidity Status"]), unsafe_allow_html=True)
    with w3:
        st.markdown("**Rainfall**"); st.markdown(status_badge(weather_result["Rainfall Status"]), unsafe_allow_html=True)
    with w4:
        st.markdown("**Overall**"); st.markdown(status_badge(weather_result["Overall Suitability"]), unsafe_allow_html=True)
    st.progress(weather_result["Weather Score"] / 100, text=f"Weather Suitability Score: {weather_result['Weather Score']}%")

    # Soil Health Analysis
    st.markdown("## 🧪 Soil Health Analysis")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Nitrogen (N)", soil_result["Nitrogen (N) Level"])
    s2.metric("Phosphorus (P)", soil_result["Phosphorus (P) Level"])
    s3.metric("Potassium (K)", soil_result["Potassium (K) Level"])
    s4.metric("pH", soil_result["pH Level"])
    st.progress(soil_result["Soil Health Score"] / 100, text=f"Overall Soil Health Score: {soil_result['Soil Health Score']}/100")
    st.markdown("**Suggestions to improve soil health:**")
    for tip in soil_result["suggestions"]:
        st.markdown(f"- {tip}")

    # Quick save to cultivation records
    st.markdown("## 📝 Save this Recommendation to Cultivation Records")
    with st.form("quick_save_form"):
        qc1, qc2 = st.columns(2)
        with qc1:
            farmer_name = st.text_input("Farmer Name")
        with qc2:
            location = st.text_input("Location")
        notes = st.text_area("Notes (optional)")
        save_clicked = st.form_submit_button("💾 Save Record")

    if save_clicked:
        if not farmer_name or not location:
            st.warning("Please enter both Farmer Name and Location before saving.")
        else:
            records_df = load_cultivation_records()
            records_df = append_row(records_df, {
                "Farmer Name": farmer_name, "Location": location, "Date": date.today().strftime("%Y-%m-%d"),
                "N": n, "P": p, "K": k, "Temperature": temperature, "Humidity": humidity, "pH": ph,
                "Rainfall": rainfall, "Recommended Crop": best_crop.title(), "Confidence": round(best_conf, 2),
                "Notes": notes,
            })
            save_cultivation_records(records_df)
            st.success("Record saved to Cultivation Records!")


# ============================================================
# PAGE: CULTIVATION RECORDS
# ============================================================
def page_cultivation_records():
    st.title("🗂️ Cultivation Records")
    records_df = load_cultivation_records()

    st.markdown("### ➕ Add a New Record")
    with st.form("add_record_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        with c1:
            farmer_name = st.text_input("Farmer Name")
            crop = st.text_input("Recommended Crop")
        with c2:
            location = st.text_input("Location")
            record_date = st.date_input("Date", value=date.today())
        c3, c4, c5, c6 = st.columns(4)
        with c3:
            n = st.number_input("N", min_value=0.0, value=0.0)
        with c4:
            p = st.number_input("P", min_value=0.0, value=0.0)
        with c5:
            k = st.number_input("K", min_value=0.0, value=0.0)
        with c6:
            conf = st.number_input("Confidence (%)", min_value=0.0, max_value=100.0, value=0.0)
        c7, c8, c9 = st.columns(3)
        with c7:
            temp = st.number_input("Temperature", min_value=0.0, value=0.0)
        with c8:
            hum = st.number_input("Humidity", min_value=0.0, value=0.0)
        with c9:
            ph = st.number_input("pH", min_value=0.0, value=0.0)
        rain = st.number_input("Rainfall", min_value=0.0, value=0.0)
        notes = st.text_area("Notes")
        add_clicked = st.form_submit_button("Add Record")

    if add_clicked:
        if not farmer_name or not location or not crop:
            st.warning("Please fill in Farmer Name, Location, and Recommended Crop.")
        else:
            records_df = append_row(records_df, {
                "Farmer Name": farmer_name, "Location": location, "Date": record_date.strftime("%Y-%m-%d"),
                "N": n, "P": p, "K": k, "Temperature": temp, "Humidity": hum, "pH": ph, "Rainfall": rain,
                "Recommended Crop": crop, "Confidence": conf, "Notes": notes,
            })
            save_cultivation_records(records_df)
            st.success("Record added successfully!")
            st.rerun()

    st.markdown("### 📋 Existing Records")
    if records_df.empty:
        st.info("No cultivation records yet. Add one above.")
        return
    st.dataframe(records_df, use_container_width=True)

    st.download_button("⬇️ Download Cultivation Records (CSV)", data=records_df.to_csv(index=False).encode("utf-8"),
                        file_name="cultivation_records.csv", mime="text/csv")


# ============================================================
# PAGE: PREDICTION HISTORY
# ============================================================
def page_prediction_history():
    st.title("📜 Prediction History")
    history_df = load_prediction_history()
    if history_df.empty:
        st.info("No predictions yet. Go to 'Crop Recommendation' to generate one.")
        return
    st.dataframe(history_df.sort_index(ascending=False), use_container_width=True)
    st.download_button("⬇️ Download Prediction History (CSV)", data=history_df.to_csv(index=False).encode("utf-8"),
                        file_name="prediction_history.csv", mime="text/csv")
    if st.button("🗑️ Clear All Prediction History"):
        save_prediction_history(pd.DataFrame(columns=HISTORY_COLUMNS))
        st.success("Prediction history cleared.")
        st.rerun()


# ============================================================
# PAGE: DASHBOARD
# ============================================================
def page_dashboard():
    st.title("📊 Dashboard")
    history_df = load_prediction_history()
    if history_df.empty:
        st.info("No prediction data yet. Make a few recommendations first.")
        return

    numeric_cols = ["N", "P", "K", "Temperature", "Humidity", "pH", "Rainfall", "Confidence", "Soil Score"]
    for col in numeric_cols:
        history_df[col] = pd.to_numeric(history_df[col], errors="coerce")

    st.markdown("### 🌾 Crop Distribution")
    crop_counts = history_df["Predicted Crop"].value_counts().reset_index()
    crop_counts.columns = ["Crop", "Count"]
    st.plotly_chart(px.bar(crop_counts, x="Crop", y="Count", color="Crop", title="Recommended crop frequency"),
                     use_container_width=True)

    st.markdown("### 🧪 Soil Health Metrics")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.box(history_df.melt(value_vars=["N", "P", "K"], var_name="Nutrient", value_name="Value"),
                                x="Nutrient", y="Value", color="Nutrient", title="N, P, K spread"),
                         use_container_width=True)
    with c2:
        st.plotly_chart(px.histogram(history_df, x="Soil Score", nbins=20, title="Soil Health Score distribution"),
                         use_container_width=True)

    st.markdown("### 📈 Prediction Statistics")
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(px.histogram(history_df, x="Confidence", nbins=20, title="Prediction confidence (%)"),
                         use_container_width=True)
    with c4:
        weather_counts = history_df["Weather Status"].value_counts().reset_index()
        weather_counts.columns = ["Status", "Count"]
        st.plotly_chart(px.pie(weather_counts, names="Status", values="Count", title="Weather suitability",
                                color="Status", color_discrete_map={"Good": "#22c55e", "Moderate": "#f59e0b", "Poor": "#ef4444"}),
                         use_container_width=True)

    st.markdown("### 🕘 Historical Recommendations")
    st.dataframe(history_df.sort_index(ascending=False), use_container_width=True)


# ============================================================
# PAGE: ABOUT
# ============================================================
def page_about():
    st.title("ℹ️ About Project")
    st.markdown("""
    ### 🌱 Crop Recommendation AI Agent

    Recommends the most suitable crop from soil nutrients (N, P, K, pH) and
    climate conditions (temperature, humidity, rainfall), with Top-3
    confidence-scored predictions and a rule-based farming advisory - no paid
    external AI API is used anywhere in this app.

    **Phase 1** (Google Colab): model training/comparison, saved as
    `crop_recommendation_model.pkl`, `scaler.pkl`, `label_encoder.pkl`.

    **Phase 2** (this app): Streamlit interface - crop recommendation with
    confidence & Top-3, AI farming assistant, soil & weather analysis,
    cultivation records, prediction history, dashboard.

    ### 🛠️ Technologies
    Python · Scikit-learn · Streamlit · Pandas · NumPy · Plotly · Joblib

    ### 👩‍💻 Author
    **Project:** Crop Recommendation AI Agent (Phase 1 + Phase 2)
    """)


# ============================================================
# ROUTER
# ============================================================
PAGES = {
    "Home": page_home,
    "Crop Recommendation": page_crop_recommendation,
    "Cultivation Records": page_cultivation_records,
    "Prediction History": page_prediction_history,
    "Dashboard": page_dashboard,
    "About": page_about,
}
PAGES[page]()
