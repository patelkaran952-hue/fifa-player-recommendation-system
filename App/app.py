import streamlit as st
import pandas as pd
import joblib

model = joblib.load("xgb.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.set_page_config(
    page_title="FIFA Market Value Predictor", page_icon="⚽", layout="wide"
)

st.title("⚽ FIFA Market Value Prediction")

st.write("Predict the market value of a football player using Machine Learning.")

age = st.slider("Age", 16, 45, 25)
overall = st.slider("Overall Rating", 40, 99, 75)
potential = st.slider("Potential", 40, 99, 80)
pace = st.slider("Pace", 20, 99, 70)
shooting = st.slider("Shooting", 20, 99, 70)
passing = st.slider("Passing", 20, 99, 70)
dribbling = st.slider("Dribbling", 20, 99, 70)
defending = st.slider("Defending", 20, 99, 50)
physic = st.slider("Physical", 20, 99, 70)

if st.button("Predict Market Value"):
    input_data = pd.DataFrame(
        {
            "age": [age],
            "overall": [overall],
            "potential": [potential],
            "pace": [pace],
            "shooting": [shooting],
            "passing": [passing],
            "dribbling": [dribbling],
            "defending": [defending],
            "physic": [physic],
        }
    )

    input_df = pd.DataFrame(columns=feature_columns)

    for col in input_data.columns:
        input_df[col] = input_data[col]

    input_df = input_df.fillna(0)

    prediction = model.predict(input_df)[0]

    st.success(f"Predicted Market Value: €{prediction / 1_000_000:.2f} Million")
