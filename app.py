
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("best_random_forest_model.pkl")

st.set_page_config(page_title="Engine Predictive Maintenance", page_icon="⚙️")

st.title("Engine Predictive Maintenance")
st.write("Enter engine sensor readings to predict the engine condition.")

with st.form("prediction_form"):
    engine_rpm = st.number_input("Engine rpm", min_value=0.0, value=800.0)
    lub_oil_pressure = st.number_input("Lub oil pressure", min_value=0.0, value=4.0)
    fuel_pressure = st.number_input("Fuel pressure", min_value=0.0, value=5.0)
    coolant_pressure = st.number_input("Coolant pressure", min_value=0.0, value=2.5)
    lub_oil_temp = st.number_input("Lub oil temp", min_value=0.0, value=75.0)
    coolant_temp = st.number_input("Coolant temp", min_value=0.0, value=80.0)

    submitted = st.form_submit_button("Predict Engine Condition")

if submitted:
    input_data = pd.DataFrame([{
        "Engine rpm": engine_rpm,
        "Lub oil pressure": lub_oil_pressure,
        "Fuel pressure": fuel_pressure,
        "Coolant pressure": coolant_pressure,
        "lub oil temp": lub_oil_temp,
        "Coolant temp": coolant_temp
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")
    st.write(f"Predicted Engine Condition: **{prediction}**")
