import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import BaggingRegressor

from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import r2_score

# -----------------------------------
# Title
# -----------------------------------
st.title("💼 Employee Salary Prediction")

# -----------------------------------
# Load Dataset
# -----------------------------------
df = pd.read_csv("Employee_Salary_Dataset.csv")

# -----------------------------------
# Show Dataset
# -----------------------------------
st.header("Dataset Preview")

st.dataframe(df.head())

# -----------------------------------
# Fill Missing Values
# -----------------------------------

numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

for col in numeric_cols:

    df[col] = df[col].fillna(df[col].median())

object_cols = df.select_dtypes(include=['object']).columns

for col in object_cols:

    df[col] = df[col].fillna(df[col].mode()[0])

# -----------------------------------
# Encode Gender Column
# -----------------------------------
le = LabelEncoder()

df['Gender'] = le.fit_transform(df['Gender'])

# -----------------------------------
# Features and Target
# -----------------------------------
X = df.drop("Salary", axis=1)

y = df["Salary"]

# -----------------------------------
# Split Dataset
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42

)

# ===================================
# RANDOM FOREST MODEL
# ===================================
rf_model = RandomForestRegressor(

    n_estimators=100,
    random_state=42

)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_score = r2_score(y_test, rf_pred)

# ===================================
# BAGGING MODEL
# ===================================
bag_model = BaggingRegressor(

    estimator=DecisionTreeRegressor(),
    n_estimators=100,
    random_state=42

)

bag_model.fit(X_train, y_train)

bag_pred = bag_model.predict(X_test)

bag_score = r2_score(y_test, bag_pred)

# -----------------------------------
# Accuracy
# -----------------------------------
st.header("📊 Model Accuracy")

st.write("🌲 Random Forest Accuracy :", round(rf_score, 2))

st.write("👜 Bagging Accuracy :", round(bag_score, 2))

# -----------------------------------
# User Input
# -----------------------------------
st.header("Enter Employee Details")

ID = st.number_input(

    "Employee ID",

    min_value=1,

    value=1

)

Experience_Years = st.number_input(

    "Experience Years",

    min_value=0,

    max_value=40,

    value=2

)

Age = st.number_input(

    "Age",

    min_value=18,

    max_value=60,

    value=25

)

Gender = st.selectbox(

    "Gender",

    ["Male", "Female"]

)

# Encode Gender Input
gender_encoded = le.transform([Gender])[0]

# -----------------------------------
# Predict Button
# -----------------------------------
if st.button("Predict Salary"):

    input_data = np.array([[

        ID,
        Experience_Years,
        Age,
        gender_encoded

    ]])

    rf_salary = rf_model.predict(input_data)

    bag_salary = bag_model.predict(input_data)

    st.success(

        f"🌲 Random Forest Predicted Salary : ₹ {rf_salary[0]:,.2f}"

    )

    st.success(

        f"👜 Bagging Predicted Salary : ₹ {bag_salary[0]:,.2f}"

    )