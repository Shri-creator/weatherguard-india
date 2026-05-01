import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests, time, json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pydeck as pdk
from datetime import datetime
from io import BytesIO
from reportlab.pdfgen import canvas

st.set_page_config(page_title='WeatherGuard India', layout='wide')

# ---------- HEADER ----------
st.markdown(f"""
<div style='background:#0b3d91;padding:10px 20px;border-radius:6px;color:white;display:flex;justify-content:space-between;'>
    <div><b>🇮🇳 WeatherGuard India</b></div>
    <div>{datetime.now().strftime('%d %b %Y | %H:%M')}</div>
</div>
""", unsafe_allow_html=True)

st.caption(f"Last Updated: {datetime.now().strftime('%d %b %Y %H:%M:%S')}")

st.markdown("""
<marquee>IMD: Heavy rainfall in Western Ghats | Heatwave alert in North India | Cyclone activity in Bay of Bengal</marquee>
""", unsafe_allow_html=True)

# ---------- LOAD DATA ----------
@st.cache_data
def load_data():
    return pd.read_csv('weather.csv', encoding='latin1')

df = load_data()

# ---------- MODEL ----------
X = df[['temp','humidity','rainfall','wind']]
y = df['risk']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = RandomForestClassifier()
model.fit(X_train,y_train)
acc = accuracy_score(y_test, model.predict(X_test))

# ---------- METRICS ----------
st.markdown("---")
c1,c2,c3 = st.columns(3)

c1.metric("Cities", len(df))
c2.metric("Accuracy", f"{acc*100:.1f}%")
c3.metric("High Risk", int((df.risk==2).sum()))

# ---------- ALERTS ----------
st.markdown("---")
st.markdown("### 🚨 Alerts")

for _, row in df.iterrows():
    if row['risk'] == 2:
        st.error(f"🔴 {row['city']} – Severe")
    elif row['risk'] == 1:
        st.warning(f"🟠 {row['city']} – Moderate")
    else:
        st.success(f"🟢 {row['city']} – Safe")

# ---------- GRAPH ----------
st.markdown("---")
st.markdown("### 📊 Weather Trends")

fig = px.line(df, x='city', y=['temp','humidity','rainfall'])
st.plotly_chart(fig, use_container_width=True)

# ---------- AI ----------
st.markdown("---")
st.markdown("### 🧠 AI Prediction")

col1,col2,col3,col4 = st.columns(4)
t = col1.slider('Temp',0,50,30)
h = col2.slider('Humidity',0,100,70)
r = col3.slider('Rainfall',0,500,120)
w = col4.slider('Wind',0,150,30)

if st.button("Predict"):
    p = model.predict([[t,h,r,w]])[0]
    st.success(f"Risk Level: {p}")

# ---------- MAP ----------
st.markdown("---")
st.markdown("### 🗺️ Geo Map")

def get_color(r):
    return [255,0,0] if r==2 else [255,165,0] if r==1 else [0,200,0]

df['color'] = df['risk'].apply(get_color)

layer_choice = st.sidebar.selectbox("Map Layer", ["Risk","Temperature","Rainfall"])

if layer_choice == "Temperature":
    layer = pdk.Layer("HeatmapLayer", df, get_position='[lon, lat]', get_weight='temp')
elif layer_choice == "Rainfall":
    layer = pdk.Layer("HeatmapLayer", df, get_position='[lon, lat]', get_weight='rainfall')
else:
    layer = pdk.Layer("ScatterplotLayer", df, get_position='[lon, lat]', get_color='color')

view = pdk.ViewState(latitude=22.5, longitude=78.9, zoom=4)
st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view))

# ---------- GEOJSON HEATMAP ----------
st.markdown("### 🌡️ State-Level Heatmap")

try:
    with open('india_states.geojson') as f:
        india_geo = json.load(f)

    state_data = pd.DataFrame({
        'state': ['Maharashtra','Delhi','Tamil Nadu','Karnataka','Gujarat'],
        'temp': [32,40,34,29,38]
    })

    fig = px.choropleth(
        state_data,
        geojson=india_geo,
        locations='state',
        featureidkey="properties.st_nm",  # <-- FIXED
        color='temp',
        color_continuous_scale="RdYlBu_r",
    )

    fig.update_geos(fitbounds="locations", visible=False)
    st.plotly_chart(fig, use_container_width=True)

except Exception as e:
    st.error(f"Heatmap error: {e}")

# ---------- CYCLONE ----------
st.markdown("### 🌪 Cyclone Simulation")

cyclone = pd.DataFrame({'lat':[10,12,15,18],'lon':[85,83,80,78]})
st.map(cyclone.rename(columns={'lat':'LAT','lon':'LON'}))

# ---------- LIVE API ----------
st.markdown("### 🌐 Live Weather")

api_key = st.sidebar.text_input("API Key")
city = st.sidebar.selectbox("City", df['city'])

if api_key:
    try:
        res = requests.get(f"https://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={api_key}&units=metric").json()
        st.info(f"{res['main']['temp']}°C | Humidity {res['main']['humidity']}%")
    except:
        st.error("API failed")

# ---------- AUTO REFRESH ----------
if st.sidebar.checkbox("Auto Refresh"):
    time.sleep(60)
    st.rerun()

# ---------- PDF ----------
if st.button("Download Report"):
    buffer = BytesIO()
    p = canvas.Canvas(buffer)
    p.drawString(100,800,"WeatherGuard Report")
    p.save()
    st.download_button("Download", buffer.getvalue(), "report.pdf")