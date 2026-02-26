import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

# -----------------------------
# Load Dataset
# -----------------------------
dataset = pd.read_csv("Customer_Churn.csv")

X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

# -----------------------------
# Handle Missing Values
# -----------------------------
imputer = SimpleImputer(missing_values=np.nan, strategy="mean")
imputer.fit(X[:, 3:5])
X[:, 3:5] = imputer.transform(X[:, 3:5])

# -----------------------------
# Encode Categorical Columns
# -----------------------------
ct = ColumnTransformer(
    transformers=[("encoder", OneHotEncoder(), [0, 1, 5, 6])],
    remainder="passthrough"
)

X = np.array(ct.fit_transform(X))

# Encode target
le = LabelEncoder()
y = le.fit_transform(y)

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1
)

# -----------------------------
# Feature Scaling
# -----------------------------
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# -----------------------------
# Train Model
# -----------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# =============================
# STREAMLIT UI
# =============================

st.title("📊 Customer Churn Prediction App")
st.markdown("Predict whether a telecom customer is likely to churn.")

st.sidebar.header("Enter Customer Details")

country = st.sidebar.selectbox("Country", ["India", "USA", "Germany"])
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
age = st.sidebar.slider("Age", 18, 70, 30)
tenure = st.sidebar.slider("Tenure (Months)", 1, 60, 12)
monthly = st.sidebar.slider("Monthly Charges", 300, 1200, 600)
contract = st.sidebar.selectbox("Contract Type", ["Monthly", "OneYear", "TwoYear"])
internet = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber"])

input_df = pd.DataFrame(
    [[country, gender, age, tenure, monthly, contract, internet]],
    columns=[
        "Country",
        "Gender",
        "Age",
        "Tenure",
        "MonthlyCharges",
        "ContractType",
        "InternetService"
    ]
)

# Apply preprocessing
input_X = ct.transform(input_df)
input_X = sc.transform(input_X)

if st.sidebar.button("Predict Churn"):
    prediction = model.predict(input_X)
    probability = model.predict_proba(input_X)[0][1]

    if prediction[0] == 1:
        st.error(f"⚠ Customer is likely to CHURN (Probability: {probability:.2f})")
    else:
        st.success(f"✅ Customer is NOT likely to churn (Probability: {1-probability:.2f})")

# =============================
# VISUALIZATIONS
# =============================

st.subheader("📈 Dataset Insights")

col1, col2 = st.columns(2)

# 1️⃣ Churn Distribution
with col1:
    fig1 = plt.figure()
    dataset["Churn"].value_counts().plot(kind="bar", color=["green", "red"])
    plt.title("Churn Distribution")
    plt.ylabel("Count")
    st.pyplot(fig1)

# 2️⃣ Monthly Charges vs Churn
with col2:
    fig2 = plt.figure()
    sns.boxplot(x="Churn", y="MonthlyCharges", data=dataset)
    plt.title("Monthly Charges vs Churn")
    st.pyplot(fig2)

# 3️⃣ Age Distribution
st.subheader("📊 Age Distribution")
fig3 = plt.figure()
plt.hist(dataset["Age"], bins=10)
plt.title("Age Histogram")
plt.xlabel("Age")
plt.ylabel("Frequency")
st.pyplot(fig3)

# =============================
# MODEL PERFORMANCE
# =============================

st.subheader("🤖 Model Performance")

st.write(f"Model Accuracy: **{accuracy:.2f}**")

cm = confusion_matrix(y_test, y_pred)

fig4 = plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig4)
