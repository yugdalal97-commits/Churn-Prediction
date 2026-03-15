#order 'Age', 'Gender', 'Tenure', 'MonthlyCharges'
#Gender male:0 female:1
# Churn yes:1 no:0

import streamlit as st
import joblib
import numpy as np

scaler=joblib.load("scaler.pkl")
model=joblib.load("model.pkl")

st.title("Churn Prediction App")

st.divider()

st.write("Enter the values and press the predict button")

st.divider()

age = st.number_input("Enter Age",min_value=16, max_value=100, value=30)

gender = st.selectbox("Enter Gender",["Male","Female"])

tenure=st.number_input("Enter Tenure",min_value=0,max_value=130, value=10)

monthlycharge=st.number_input("Enter the Monthly Charge", min_value=30,max_value=150)

st.divider()

predbtn=st.button("Predict")

if predbtn:

    gender_selected = 1 if gender == "Female" else 0

    x=[age,gender_selected,tenure,monthlycharge]

    x1=np.array(x)

    xarray=scaler.transform([x1])

    pred=model.predict(xarray)[0]

    predicted = "Yes" if pred == 1 else "No"

    st.write(f"Predicted:{predicted}")

else:
    st.write("Please enter all values")
# if gender:
#     gender_selected = 1 if gender == "Female" else 0


