import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ------------------------------
# 🎯 App Title
# ------------------------------
st.set_page_config(page_title="Credit Card Default Prediction", page_icon="💳")
st.title("💳 Credit Card Default Prediction App")
st.write("This app predicts whether a customer will *default on their credit card payment* next month based on their details.")

# ------------------------------
# 📂 Load Dataset
# ------------------------------
@st.cache_data
def load_data():
    data = pd.read_excel("UCI_Credit_Card.xlsx")
    return data

data = load_data()

# ------------------------------
# ⚙ Prepare Data
# ------------------------------
X = data.drop(['default.payment.next.month', 'ID'], axis=1)
y = data['default.payment.next.month']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ------------------------------
# 🧍 User Input
# ------------------------------
st.sidebar.header("Enter Customer Details:")

LIMIT_BAL = st.sidebar.number_input("Credit Limit (LIMIT_BAL)", 1000, 1000000, 20000)
AGE = st.sidebar.slider("Age", 21, 79, 30)
BILL_AMT1 = st.sidebar.number_input("Bill Amount (BILL_AMT1)", 0, 1000000, 5000)
PAY_AMT1 = st.sidebar.number_input("Payment Amount (PAY_AMT1)", 0, 1000000, 2000)
PAY_0 = st.sidebar.slider("Last Payment Status (PAY_0)", -2, 8, 0)

if st.sidebar.button("Predict Default"):
    sample = pd.DataFrame({
        'LIMIT_BAL': [LIMIT_BAL],
        'SEX': [1],
        'EDUCATION': [2],
        'MARRIAGE': [1],
        'AGE': [AGE],
        'PAY_0': [PAY_0],
        'PAY_2': [0],
        'PAY_3': [0],
        'PAY_4': [0],
        'PAY_5': [0],
        'PAY_6': [0],
        'BILL_AMT1': [BILL_AMT1],
        'BILL_AMT2': [0],
        'BILL_AMT3': [0],
        'BILL_AMT4': [0],
        'BILL_AMT5': [0],
        'BILL_AMT6': [0],
        'PAY_AMT1': [PAY_AMT1],
        'PAY_AMT2': [0],
        'PAY_AMT3': [0],
        'PAY_AMT4': [0],
        'PAY_AMT5': [0],
        'PAY_AMT6': [0]
    })

    prediction = model.predict(sample)
    result = "⚠ Customer Will Default" if prediction[0] == 1 else "✅ Customer Will Not Default"

    st.subheader("Prediction Result:")
    st.success(result if prediction[0] == 0 else result)

# ------------------------------
# 📊 Show Sample Data
# ------------------------------
if st.checkbox("Show Sample Data"):
    st.dataframe(data.head(10))
