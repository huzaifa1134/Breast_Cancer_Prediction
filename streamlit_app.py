import streamlit as st
import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer

# Model ko load karein
model = joblib.load('cancer_model.joblib')
cancer = load_breast_cancer()
feature_names = cancer.feature_names

# Streamlit app ka interface
st.title("Breast Cancer Predictor")
st.write("30 cells ki measurements daal kar check karein ke tumor cancerous hai ya nahin.")

# 30 input fields
inputs = {}
for name in feature_names:
    inputs[name] = st.number_input(f'{name.replace("_", " ").title()}', value=0.0)

# Prediction function
def predict():
    features = np.array([[inputs[name] for name in feature_names]])
    prediction = model.predict(features)[0]

    if prediction == 0:
        st.error("Nateeja: Malignant (Cancerous)")
    else:
        st.success("Nateeja: Benign (Non-Cancerous)")

# Predict button
if st.button('Predict'):
    predict()