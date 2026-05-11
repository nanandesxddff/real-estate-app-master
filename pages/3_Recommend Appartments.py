import streamlit as st
import pickle
import pandas as pd
import numpy as np

st.set_page_config(page_title="Recommender · Gurgaon RE", page_icon="🔍", layout="wide")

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
.page-header h1 { font-family: 'Playfair Display', serif; font-size: 2.2rem; margin: 0 0 8px 0; }
.page-header p { color: #94b8c8; font-size: 0.95rem; margin: 0; }

.section-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.3rem;
    color: #1a2b3c;
    border-bottom: 2px solid #e0e8f0;
    padding-bottom: 8px;
    margin: 32px 0 16px 0;
}

.result-item {
    background: #f7f9fc;
    border: 1px solid #e0e8f0;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.result-name { font-weight: 500; color: #1a2b3c; font-size: 1rem; }
.result-score {
    background: #2c5364;
    color: white;
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.8rem;
    font-weight: 500;
}
.nearby-item {
    background: #f0f7f4;
    border: 1px solid #c8e6d8;
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.nearby-name { color: #1a3c2b; font-weight: 500; }
.nearby-dist { color: #5a9e7a; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_data():
    location_df = pickle.load(open('datasets/location_distance.pkl', 'rb'))
    cosine_sim1 = pickle.load(open('datasets/cosine_sim1.pkl', 'rb'))
    cosine_sim2 = pickle.load(open('datasets/cosine_sim2.pkl', 'rb'))
    cosine_sim3 = pickle.load(open('datasets/cosine_sim3.pkl', 'rb'))
    return location_df, cosine_sim1, cosine_sim2, cosine_sim3

try:
    location_df, cosine_sim1, cosine_sim2, cosine_sim3 = load_data()
except Exception as e:
    st.error(f"Could not load datasets: {e}")
    st.stop()

# ── Recommender function ──────────────────────────────────────────────────────
def recommend_properties(property_name: str, top_n: int = 5) -> pd.DataFrame:
    """Return top_n similar properties with weighted cosine similarity."""
    cosine_sim_matrix = 0.5 * cosine_sim1 + 0.8 * cosine_sim2 + 1.0 * cosine_sim3
    idx = location_df.index.get_loc(property_name)
    sim_scores = sorted(enumerate(cosine_sim_matrix[idx]), key=lambda x: x[1], reverse=True)
    top = sim_scores[1:top_n + 1]
    return pd.DataFrame({
        'Apartment': location_df.index[[i for i, _ in top]].tolist(),
        'Similarity Score': [round(s, 4) for _, s in top],
        'Match %': [f"{round(s * 100, 1)}%" for _, s in top],
    })

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
  <h1>🔍 Apartment Recommender</h1>
  <p>Find nearby properties by radius, or get AI-powered similarity recommendations based on your favourite apartment.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["📍 Search by Location Radius", "🤝 Similarity Recommendations"])

# ── Tab 1: Location Search ────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Nearby Apartments</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns([3, 1, 1])
    with c1:
        selected_location = st.selectbox('Reference Location', sorted(location_df.columns.tolist()), key='loc_sel')
    with c2:
        radius = st.number_input('Radius (km)', min_value=0.5, max_value=50.0, value=5.0, step=0.5)
    with c3:
        st.markdown("<br>", unsafe_allow_html=True)
        search_btn = st.button('🔎 Search', use_container_width=True, type="primary")

    if search_btn:
        result_ser = (
            location_df[location_df[selected_location] < radius * 1000][selected_location]
            .sort_values()
        )
        if result_ser.empty:
            st.info(f"No apartments found within {radius} km of **{selected_location}**. Try increasing the radius.")
        else:
            st.success(f"Found **{len(result_ser)}** apartment(s) within {radius} km of **{selected_location}**")
            for name, dist_m in result_ser.items():
                dist_km = round(dist_m / 1000, 1)
                bar_w = min(int((dist_m / (radius * 1000)) * 100), 100)
                st.markdown(f"""
                <div class="nearby-item">
                  <span class="nearby-name">{name}</span>
                  <span class="nearby-dist">📍 {dist_km} km away</span>
                </div>
                """, unsafe_allow_html=True)

# ── Tab 2: Similarity Recommendations ────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Similar Apartments</div>', unsafe_allow_html=True)

    c4, c5, c6 = st.columns([3, 1, 1])
    with c4:
        selected_apt = st.selectbox('Select an Apartment', sorted(location_df.index.tolist()), key='apt_sel')
    with c5:
        top_n = st.number_input('Results', min_value=3, max_value=15, value=5, step=1)
    with c6:
        st.markdown("<br>", unsafe_allow_html=True)
        rec_btn = st.button('✨ Recommend', use_container_width=True, type="primary")

    if rec_btn:
        rec_df = recommend_properties(selected_apt, top_n=int(top_n))
        st.success(f"Top {top_n} apartments similar to **{selected_apt}**")

        # Styled result cards
        for _, row in rec_df.iterrows():
            st.markdown(f"""
            <div class="result-item">
              <span class="result-name">🏢 {row['Apartment']}</span>
              <span class="result-score">Match {row['Match %']}</span>
            </div>
            """, unsafe_allow_html=True)

        # Expandable dataframe for power users
        with st.expander("View raw scores table"):
            st.dataframe(rec_df, use_container_width=True, hide_index=True)

    else:
        st.info("👆 Select an apartment and click **Recommend** to see similar properties.")
