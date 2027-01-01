import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('model/customer_churn.pkl')

#page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="centered"
    )

#head of the application
st.title("Customer Churn Prediction")
st.write("This application predicts whether a customer is likely to leave")

st.divider()

st.subheader(
    "Enter Customer Details"
)

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    step=1
)

tenure_months = st.number_input(
    "Tenure months",
    min_value=0,
    max_value=100,
    step=1
)

monthly_charges = st.number_input(
    "Monthly Charges",
    min_value=0,
    max_value=1000,
    step=1
)   

contract_type = st.selectbox(
    "Contract Type",
    options=["Month-to-month", "One year", "Two year"]
)

internet_service = st.selectbox(
    "Internet Service",
    options=["DSL", "Fiber optic", "No"]
)

support_calls = st.number_input(
    "Support Calls",
    min_value=0,
    max_value=50,
    step=1
)

payment_method = st.selectbox(
    "Payment Method",
    options=["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
)


# Prediction button
if st.button("Predict Churn", type="primary"):
    input_data = pd.DataFrame({
        'age': [age],
        'tenure_months': [tenure_months],
        'monthly_charges': [monthly_charges],
        'support_calls': [support_calls],
        'contract_type': [contract_type],
        'internet_service': [internet_service],
        'payment_method': [payment_method]
    })

    # prediction
    prediction = model.predict(input_data)[0]
    
    st.subheader("Prediction Result")
    
    st.success(f"Predicted Churn: {prediction}")
    
    if prediction == "Yes":
        st.error("Customer is likely to Leave!")

    else:
        st.success("Customer is likely to Stay!")

        
    st.info(
        "This is an educational Machine Learning prediction. It is not a guarantee of actual customer behavior."
    )

