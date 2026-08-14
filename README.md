# 📊 Customer Churn Prediction using Machine Learning

<p align="center">
  <b>End-to-End Machine Learning Classification Project</b>
</p>

<p align="center">
  Predict whether a customer is likely to churn using Machine Learning classification algorithms.
</p>

---

## 📌 Project Overview

Customer churn is an important business problem for subscription-based companies. Identifying customers who are likely to leave can help businesses take proactive retention strategies.

This project develops an **end-to-end Machine Learning classification system** to predict customer churn.

The project covers the complete Machine Learning workflow:

- Data Loading
- Data Understanding
- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Categorical Encoding
- Train-Test Split
- Feature Scaling
- Multiple Classification Models
- Model Evaluation
- Cross-Validation
- Hyperparameter Tuning
- Final Model Selection
- Model Serialization using Joblib

After comparing multiple classification algorithms, **Logistic Regression** was selected as the final model based on its cross-validation F1 score and test-set performance.

---

## 🎯 Problem Statement

The objective of this project is to build a Machine Learning classification model that can predict whether a customer will:

- **Stay with the company**
- **Churn from the company**

The model can help businesses identify customers who are at higher risk of leaving and support customer retention strategies.

---

## 🎯 Project Objectives

- Understand customer churn patterns.
- Perform data cleaning and preprocessing.
- Analyze customer characteristics using EDA.
- Convert categorical data into numerical features.
- Prepare data for Machine Learning.
- Train multiple classification algorithms.
- Compare model performance using multiple evaluation metrics.
- Perform 5-Fold Cross-Validation.
- Perform hyperparameter tuning.
- Select the best-performing model.
- Evaluate the final model on unseen test data.
- Save the trained model and preprocessing objects using Joblib.

---

## 📂 Dataset

This project uses the **Telco Customer Churn dataset**.

The dataset contains information about customers, their subscribed services, contract details, billing information, and churn status.

### Important Features

| Feature | Description |
|---|---|
| customerID | Unique customer identifier |
| gender | Customer gender |
| SeniorCitizen | Whether the customer is a senior citizen |
| Partner | Whether the customer has a partner |
| Dependents | Whether the customer has dependents |
| tenure | Number of months the customer has stayed |
| PhoneService | Whether phone service is subscribed |
| MultipleLines | Multiple lines subscription |
| InternetService | Type of internet service |
| OnlineSecurity | Online security subscription |
| OnlineBackup | Online backup subscription |
| DeviceProtection | Device protection subscription |
| TechSupport | Technical support subscription |
| StreamingTV | Streaming TV subscription |
| StreamingMovies | Streaming movies subscription |
| Contract | Customer contract type |
| PaperlessBilling | Whether paperless billing is enabled |
| PaymentMethod | Customer payment method |
| MonthlyCharges | Monthly amount charged |
| TotalCharges | Total amount charged |
| Churn | Whether the customer churned |

### Target Variable

**Churn**

```text
Yes → Customer churned
No  → Customer did not churn
