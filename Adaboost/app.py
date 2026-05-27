import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score

# ---------------------------------------------------
# CREATE FOLDERS
# ---------------------------------------------------

os.makedirs("models", exist_ok=True)

# ---------------------------------------------------
# PAGE TITLE
# ---------------------------------------------------

st.title("Titanic Survival Prediction using AdaBoost")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

df = pd.read_csv("data/Titanic-Dataset.csv")

# ---------------------------------------------------
# DATA PREPROCESSING
# ---------------------------------------------------

# Remove unnecessary columns

df.drop(
    ["PassengerId", "Name", "Ticket", "Cabin"],
    axis=1,
    inplace=True
)

# Handle missing values

df["Age"].fillna(df["Age"].mean(), inplace=True)

df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# Encode categorical columns

encoder = LabelEncoder()

df["Sex"] = encoder.fit_transform(df["Sex"])

df["Embarked"] = encoder.fit_transform(df["Embarked"])

# ---------------------------------------------------
# FEATURES AND TARGET
# ---------------------------------------------------

X = df.drop("Survived", axis=1)

y = df["Survived"]

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------
# FEATURE SCALING
# ---------------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# Save scaler

pickle.dump(
    scaler,
    open("models/scaler.pkl", "wb")
)

# ---------------------------------------------------
# ADABOOST MODEL
# ---------------------------------------------------

model = AdaBoostClassifier(
    n_estimators=100,
    learning_rate=1.0,
    random_state=42
)

model.fit(X_train, y_train)

# Save model

pickle.dump(
    model,
    open("models/adaboost_model.pkl", "wb")
)

# ---------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

st.subheader("Model Accuracy")

st.write(f"Accuracy : {accuracy:.2f}")

# ---------------------------------------------------
# USER INPUTS
# ---------------------------------------------------

st.subheader("Passenger Details")

Pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

Sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

Age = st.slider(
    "Age",
    1,
    80,
    25
)

SibSp = st.slider(
    "Siblings/Spouses Aboard",
    0,
    8,
    0
)

Parch = st.slider(
    "Parents/Children Aboard",
    0,
    6,
    0
)

Fare = st.slider(
    "Fare",
    0.0,
    600.0,
    50.0
)

Embarked = st.selectbox(
    "Embarked",
    ["C", "Q", "S"]
)

# ---------------------------------------------------
# ENCODING INPUTS
# ---------------------------------------------------

Sex = 1 if Sex == "Male" else 0

embarked_map = {
    "C": 0,
    "Q": 1,
    "S": 2
}

Embarked = embarked_map[Embarked]

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

if st.button("Predict Survival"):

    input_data = np.array([[
        Pclass,
        Sex,
        Age,
        SibSp,
        Parch,
        Fare,
        Embarked
    ]])

    # Scale input

    input_data = scaler.transform(input_data)

    # Prediction

    prediction = model.predict(input_data)

    if prediction[0] == 1:

        st.success("Passenger Survived")

    else:

        st.error("Passenger Did Not Survive")