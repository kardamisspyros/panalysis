import streamlit as st
import app_paths  # noqa: F401  — installs source-package paths before first-party imports
from data_bridge import MarketDataBridge
import plotly.graph_objects as go

st.set_page_config(page_title="QuantBuilder UI", layout="wide")

st.title("📈 No-Code Trading Bridge")

# Sidebar for controls
symbol = st.sidebar.text_input("Asset Symbol", value="SPY")
timeframe = st.sidebar.selectbox("Timeframe", ["1", "5", "15", "60", "D"])

bridge = MarketDataBridge()
data = bridge.get_prices(symbol=symbol, interval=timeframe)

# Display the data
st.subheader(f"Live Data for {symbol}")
st.dataframe(data.tail(10))

# Quick Visualization
fig = go.Figure(data=[go.Candlestick(x=data['Time'],
                open=data['Open'], high=data['High'],
                low=data['Low'], close=data['Close'])])
st.plotly_chart(fig, use_container_width=True)