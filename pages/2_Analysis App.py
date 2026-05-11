import streamlit as st
import pandas as pd
import plotly.express as px
import pickle
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Analytics · Gurgaon RE", page_icon="📊", layout="wide")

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
.chart-caption { color: #8096a7; font-size: 0.82rem; margin-top: -8px; margin-bottom: 16px; }
</style>
""", unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    new_df = pd.read_csv('datasets/data_viz1.csv')
    feature_text = pickle.load(open('datasets/feature_text.pkl', 'rb'))
    return new_df, feature_text

try:
    new_df, feature_text = load_data()
except Exception as e:
    st.error(f"Could not load datasets: {e}")
    st.stop()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
  <h1>📊 Market Analytics</h1>
  <p>Explore geo-maps, price distributions, BHK breakdowns and feature trends across Gurgaon sectors.</p>
</div>
""", unsafe_allow_html=True)

# ── Summary KPIs ──────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Properties", f"{len(new_df):,}")
k2.metric("Avg Price", f"₹{new_df['price'].mean():.2f} Cr")
k3.metric("Avg Price/Sqft", f"₹{new_df['price_per_sqft'].mean():,.0f}")
k4.metric("Sectors", new_df['sector'].nunique())

# ── 1. Geo Map ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Sector Price per Sqft — Geo Map</div>', unsafe_allow_html=True)
st.markdown('<div class="chart-caption">Bubble size = avg built-up area · Color = avg price per sqft</div>', unsafe_allow_html=True)

group_df = new_df.groupby('sector')[['price', 'price_per_sqft', 'built_up_area', 'latitude', 'longitude']].mean()

fig_map = px.scatter_mapbox(
    group_df, lat="latitude", lon="longitude",
    color="price_per_sqft", size='built_up_area',
    color_continuous_scale=px.colors.sequential.Plasma,
    zoom=10, center=dict(lat=28.4595, lon=77.0266),
    hover_name=group_df.index,
    hover_data={"price_per_sqft": ":,.0f", "built_up_area": ":,.0f"},
    labels={"price_per_sqft": "Price/Sqft (₹)", "built_up_area": "Avg Area (sqft)"},
)
fig_map.update_layout(mapbox_style="open-street-map", height=550, margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig_map, use_container_width=True)

# ── 2. Word Cloud ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Property Features — Word Cloud</div>', unsafe_allow_html=True)
st.markdown('<div class="chart-caption">Most commonly advertised features across all listings</div>', unsafe_allow_html=True)

wordcloud = WordCloud(
    width=1400, height=500,
    background_color='#0f2027',
    colormap='cool',
    stopwords={'s'},
    min_font_size=10,
    max_words=120,
).generate(feature_text)

fig_wc, ax = plt.subplots(figsize=(14, 5))
fig_wc.patch.set_facecolor('#0f2027')
ax.imshow(wordcloud.to_array(), interpolation='bilinear')
ax.axis("off")
plt.tight_layout(pad=0)
st.pyplot(fig_wc)

# ── 3. Area vs Price ──────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Built-Up Area vs Price</div>', unsafe_allow_html=True)

c1, c2 = st.columns([1, 4])
with c1:
    property_type = st.selectbox('Property Type', ['flat', 'house'], key='area_price_pt')
with c2:
    pass

filtered = new_df[new_df['property_type'] == property_type]
fig_area = px.scatter(
    filtered, x="built_up_area", y="price", color="bedRoom",
    title=f"Area vs Price — {property_type.title()}s",
    labels={"built_up_area": "Built-Up Area (sqft)", "price": "Price (Cr ₹)", "bedRoom": "BHK"},
    color_continuous_scale=px.colors.sequential.Viridis,
    opacity=0.75,
    hover_data={"sector": True},
)
fig_area.update_layout(height=450)
st.plotly_chart(fig_area, use_container_width=True)

# ── 4. BHK Pie ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">BHK Distribution by Sector</div>', unsafe_allow_html=True)

sector_options = ['overall'] + sorted(new_df['sector'].unique().tolist())
c3, _ = st.columns([1, 3])
with c3:
    selected_sector = st.selectbox('Sector', sector_options, key='bhk_sector')

pie_data = new_df if selected_sector == 'overall' else new_df[new_df['sector'] == selected_sector]
fig_pie = px.pie(
    pie_data, names='bedRoom',
    title=f"BHK Mix — {selected_sector.title()}",
    color_discrete_sequence=px.colors.sequential.Plasma_r,
    hole=0.35,
)
fig_pie.update_traces(textposition='inside', textinfo='percent+label')
fig_pie.update_layout(height=420)
st.plotly_chart(fig_pie, use_container_width=True)

# ── 5. BHK Box Plot ───────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Price Range by BHK</div>', unsafe_allow_html=True)
st.markdown('<div class="chart-caption">Box plots show median, IQR, and outliers for 1–4 BHK properties</div>', unsafe_allow_html=True)

fig_box = px.box(
    new_df[new_df['bedRoom'] <= 4], x='bedRoom', y='price',
    color='bedRoom',
    title='BHK Price Spread',
    labels={"bedRoom": "Bedrooms", "price": "Price (Cr ₹)"},
    color_discrete_sequence=px.colors.sequential.Plasma_r,
)
fig_box.update_layout(showlegend=False, height=420)
st.plotly_chart(fig_box, use_container_width=True)

# ── 6. Price Distribution by Property Type ───────────────────────────────────
st.markdown('<div class="section-header">Price Distribution — Flat vs House</div>', unsafe_allow_html=True)

fig_dist, ax = plt.subplots(figsize=(12, 4))
fig_dist.patch.set_facecolor('white')
sns.histplot(new_df[new_df['property_type'] == 'house']['price'],
             label='House', kde=True, color='#2c5364', alpha=0.6, ax=ax)
sns.histplot(new_df[new_df['property_type'] == 'flat']['price'],
             label='Flat', kde=True, color='#e8956d', alpha=0.6, ax=ax)
ax.set_xlabel('Price (Cr ₹)', fontsize=11)
ax.set_ylabel('Count', fontsize=11)
ax.legend(fontsize=11)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
st.pyplot(fig_dist)

# ── 7. Sector-level Price Heatmap (bonus) ────────────────────────────────────
st.markdown('<div class="section-header">Top 15 Sectors — Avg Price per Sqft</div>', unsafe_allow_html=True)

top_sectors = (new_df.groupby('sector')['price_per_sqft']
               .mean()
               .sort_values(ascending=False)
               .head(15)
               .reset_index())

fig_bar = px.bar(
    top_sectors, x='price_per_sqft', y='sector', orientation='h',
    color='price_per_sqft',
    color_continuous_scale=px.colors.sequential.Plasma,
    labels={"price_per_sqft": "Avg Price/Sqft (₹)", "sector": "Sector"},
)
fig_bar.update_layout(height=480, yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
st.plotly_chart(fig_bar, use_container_width=True)
