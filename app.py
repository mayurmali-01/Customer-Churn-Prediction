import streamlit as st
import pandas as pd
import joblib


# ---------------------------------------------------
# Page Configuration
# ---------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ---------------------------------------------------
# Load Model Files
# ---------------------------------------------------

model = joblib.load("Models/logistic_regression_model.pkl")
scaler = joblib.load("Models/scaler.pkl")
feature_columns = joblib.load("Models/feature_columns.pkl")


# ---------------------------------------------------
# Title
# ---------------------------------------------------

st.title("📊 Customer Churn Prediction")

st.write(
    "Enter the customer's information below to predict whether "
    "the customer is likely to churn."
)

st.divider()


# ---------------------------------------------------
# Customer Information
# ---------------------------------------------------

st.subheader("👤 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

with col2:
    senior_citizen = st.selectbox(
        "Senior Citizen",
        ["No", "Yes"]
    )

with col3:
    partner = st.selectbox(
        "Partner",
        ["No", "Yes"]
    )


col1, col2, col3 = st.columns(3)

with col1:
    dependents = st.selectbox(
        "Dependents",
        ["No", "Yes"]
    )

with col2:
    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=100,
        value=12
    )

with col3:
    phone_service = st.selectbox(
        "Phone Service",
        ["No", "Yes"]
    )


# ---------------------------------------------------
# Internet & Services
# ---------------------------------------------------

st.subheader("🌐 Internet & Services")

col1, col2, col3 = st.columns(3)

with col1:
    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

with col2:
    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

with col3:
    online_security = st.selectbox(
        "Online Security",
        ["No", "Yes", "No internet service"]
    )


col1, col2, col3 = st.columns(3)

with col1:
    online_backup = st.selectbox(
        "Online Backup",
        ["No", "Yes", "No internet service"]
    )

with col2:
    device_protection = st.selectbox(
        "Device Protection",
        ["No", "Yes", "No internet service"]
    )

with col3:
    tech_support = st.selectbox(
        "Tech Support",
        ["No", "Yes", "No internet service"]
    )


col1, col2 = st.columns(2)

with col1:
    streaming_tv = st.selectbox(
        "Streaming TV",
        ["No", "Yes", "No internet service"]
    )

with col2:
    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["No", "Yes", "No internet service"]
    )


# ---------------------------------------------------
# Contract & Billing
# ---------------------------------------------------

st.subheader("💳 Contract & Billing")

col1, col2, col3 = st.columns(3)

with col1:
    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

with col2:
    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["No", "Yes"]
    )

with col3:
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )


col1, col2 = st.columns(2)

with col1:
    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0,
        step=1.0
    )

with col2:
    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=monthly_charges * tenure,
        step=1.0
    )


st.divider()


# ---------------------------------------------------
# Prediction
# ---------------------------------------------------

if st.button(
    "🔮 Predict Customer Churn",
    use_container_width=True
):

    # Create input dataframe
    input_data = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [
            1 if senior_citizen == "Yes" else 0
        ],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
    })


    # ------------------------------------------------
    # Encode categorical variables
    # ------------------------------------------------

    input_encoded = pd.get_dummies(input_data)


    # ------------------------------------------------
    # Align with training features
    # ------------------------------------------------

    input_encoded = input_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )


    # ------------------------------------------------
    # Scale features
    # ------------------------------------------------

    input_scaled = scaler.transform(input_encoded)


    # ------------------------------------------------
    # Prediction
    # ------------------------------------------------

    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(
        input_scaled
    )[0][1]


    # ------------------------------------------------
    # Display Result
    # ------------------------------------------------

    st.subheader("📈 Prediction Result")

    if prediction == 1:

        st.error(
            "⚠️ Customer is likely to CHURN"
        )

        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

    else:

        st.success(
            "✅ Customer is likely to STAY"
        )

        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )


    # ------------------------------------------------
    # Customer Summary
    # ------------------------------------------------

    st.subheader("📋 Customer Summary")

    summary = pd.DataFrame({
        "Feature": [
            "Gender",
            "Senior Citizen",
            "Partner",
            "Dependents",
            "Tenure",
            "Internet Service",
            "Contract",
            "Monthly Charges",
            "Total Charges"
        ],

        "Value": [
            gender,
            senior_citizen,
            partner,
            dependents,
            f"{tenure} months",
            internet_service,
            contract,
            f"${monthly_charges:.2f}",
            f"${total_charges:.2f}"
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )
