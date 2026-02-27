import joblib
import numpy as np
import pandas as pd
import streamlit as st

from forecast import forecast_next_days
from utils import preprocess_data

st.title("🌦️ Weather Forecasting using LSTM")

uploaded_file = st.file_uploader("Upload Kaggle Weather CSV", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Dataset Preview")
    st.dataframe(df.head())

    feature_columns = ['Pressure', 'Wind_Speed', 'temp_min(c)','temp_max(c)', 'normalized_label']
    scaled_data, scaler = preprocess_data(df, feature_columns)

    if st.button("Forecast Next 7 Days"):
        predictions = forecast_next_days(scaled_data)

        st.subheader("📈 7-Day Temperature Forecast")
        st.line_chart(predictions)

        for i, temp in enumerate(predictions):
            if temp > 40:
                st.warning(f"Day {i+1}: Heatwave Warning ({temp:.2f}°C)")