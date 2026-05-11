import streamlit as st
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Price Predictor · Gurgaon RE", page_icon="💰", layout="wide")

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=DM+Sans:wght@300;400;500&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.page-header {
    background: linear-gradient(120deg, #1a2b3c 0%, #2c5364 100%);
    border-radius: 16px;
    padding: 36px 40px;
    margin-bottom: 32px;
    color: #f0e6d3;
}
.page-header h1 {
    font-family: 'Playfair Display', serif;
    font-size: 2.2rem;
    margin: 0 0 8px 0;
}
.page-header p { color: #94b8c8; font-size: 0.95rem; margin: 0; }

.section-label {
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: .12em;
    text-transform: uppercase;
    color: #8096a7;
    margin-bottom: 12px;
}

.result-card {
    background: linear-gradient(135deg, #0f2027, #2c5364);
    border-radius: 16px;
    padding: 36px;
    text-align: center;
    color: white;
    margin-top: 8px;
}
.result-card .label { font-size: 0.85rem; color: #94b8c8; margin-bottom: 8px; }
.result-card .range {
    font-family: 'Playfair Display', serif;
    font-size: 2.4rem;
    color: #f0e6d3;
    line-height: 1.2;
}
.result-card .sub { color: #7fb3c8; font-size: 0.82rem; margin-top: 8px; }

.stSelectbox label, .stNumberInput label { font-size: 0.85rem !important; color: #3b5269 !important; }
</style>
""", unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_assets():
    try:
        with open(ROOT / 'df.pkl', 'rb') as f:
            df = pickle.load(f)
        with open(ROOT / 'pipeline.pkl', 'rb') as f:
            pipeline = pickle.load(f)
        return df, pipeline
    except Exception as e:
        st.warning(f"Could not load pickle files ({type(e).__name__}). Loading CSV fallback — predictions unavailable.")
        df = pd.read_csv(ROOT / 'gurgaon_properties_post_feature_selection_v2.csv')
        return df, None

df, pipeline = load_assets()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
  <h1>💰 Price Predictor</h1>
  <p>Fill in the property details below and get an estimated price range powered by machine learning.</p>
</div>
""", unsafe_allow_html=True)

# ── Form ──────────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([3, 2], gap="large")

with col_left:
    st.markdown('<div class="section-label">Property Details</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        property_type = st.selectbox('Property Type', ['flat', 'house'])
    with c2:
        sector = st.selectbox('Sector', sorted(df['sector'].unique().tolist()))

    c3, c4, c5 = st.columns(3)
    with c3:
        bedrooms = float(st.selectbox('Bedrooms', sorted(df['bedRoom'].unique().tolist())))
    with c4:
        bathroom = float(st.selectbox('Bathrooms', sorted(df['bathroom'].unique().tolist())))
    with c5:
        balcony = st.selectbox('Balconies', sorted(df['balcony'].unique().tolist()))

    c6, c7 = st.columns(2)
    with c6:
        built_up_area = float(st.number_input('Built-Up Area (sq ft)', min_value=0.0, step=50.0))
    with c7:
        property_age = st.selectbox('Property Age', sorted(df['agePossession'].unique().tolist()))

    st.markdown('<div class="section-label" style="margin-top:16px">Additional Features</div>', unsafe_allow_html=True)

    c8, c9 = st.columns(2)
    with c8:
        servant_room = float(st.selectbox('Servant Room', [0.0, 1.0], format_func=lambda x: 'Yes' if x else 'No'))
    with c9:
        store_room = float(st.selectbox('Store Room', [0.0, 1.0], format_func=lambda x: 'Yes' if x else 'No'))

    c10, c11, c12 = st.columns(3)
    with c10:
        furnishing_type = st.selectbox('Furnishing', sorted(df['furnishing_type'].unique().tolist()))
    with c11:
        luxury_category = st.selectbox('Luxury Category', sorted(df['luxury_category'].unique().tolist()))
    with c12:
        floor_category = st.selectbox('Floor Category', sorted(df['floor_category'].unique().tolist()))

with col_right:
    st.markdown('<div class="section-label">Prediction</div>', unsafe_allow_html=True)

    predict_clicked = st.button('🔮 Predict Price', use_container_width=True, type="primary")

    if predict_clicked:
        if pipeline is None:
            st.error("⚠️ Model unavailable. Please train and save `pipeline.pkl` first by running the model-selection notebook.")
        elif built_up_area <= 0:
            st.warning("Please enter a valid Built-Up Area greater than 0.")
        else:
            data = [[property_type, sector, bedrooms, bathroom, balcony,
                     property_age, built_up_area, servant_room, store_room,
                     furnishing_type, luxury_category, floor_category]]
            columns = ['property_type', 'sector', 'bedRoom', 'bathroom', 'balcony',
                       'agePossession', 'built_up_area', 'servant room', 'store room',
                       'furnishing_type', 'luxury_category', 'floor_category']
            one_df = pd.DataFrame(data, columns=columns).astype(object)

            base_price = np.expm1(pipeline.predict(one_df))[0]
            low = round(base_price - 0.22, 2)
            high = round(base_price + 0.22, 2)

            st.markdown(f"""
            <div class="result-card">
              <div class="label">Estimated Price Range</div>
              <div class="range">₹{low} Cr – ₹{high} Cr</div>
              <div class="sub">{property_type.title()} · {sector} · {int(bedrooms)} BHK</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Quick summary metrics
            st.markdown("<br>", unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("Mid-point estimate", f"₹{round(base_price, 2)} Cr")
            m2.metric("Price per sq ft (est.)", f"₹{round((base_price * 1e7) / built_up_area):,}" if built_up_area > 0 else "–")
    else:
        st.info("👈 Fill in the property details on the left and click **Predict Price**.")
