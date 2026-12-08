import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.metrics import classification_report, confusion_matrix

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="wide")

st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to estimate the likelihood of survival using a machine-learning model trained on the Titanic dataset.")

DATA_PATH = Path(__file__).parent / "titanic.csv"
MODEL_PATH = Path(__file__).parent / "model.pkl"
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
NUMERIC_FEATURES = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_FEATURES = ["Sex", "Embarked"]

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    required = FEATURES + ["Survived"]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    data = data[required].copy()
    data["Survived"] = pd.to_numeric(data["Survived"], errors="coerce")
    data = data.dropna(subset=["Survived"])
    data["Survived"] = data["Survived"].astype(int)
    return data

@st.cache_resource
def load_model_artifact():
    return joblib.load(MODEL_PATH)

try:
    data = load_data()
    artifact = load_model_artifact()
    model = artifact["model"]
    accuracy = artifact["accuracy"]
    y_test = artifact["y_test"]
    predictions = artifact["predictions"]
except Exception as exc:
    st.error(f"The app could not load or train the model: {exc}")
    st.info("Check that titanic.csv and model.pkl are in the same GitHub folder as app.py.")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Dataset records", f"{len(data):,}")
m2.metric("Model test accuracy", f"{accuracy:.1%}")
m3.metric("Input features", len(FEATURES))

st.divider()
predict_tab, explore_tab, performance_tab = st.tabs(["🔮 Make a Prediction", "📊 Explore Dataset", "📈 Model Performance"])

with predict_tab:
    st.subheader("Passenger information")
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox("Passenger class", [1, 2, 3], index=2, help="1 = First class, 2 = Second class, 3 = Third class")
        sex = st.selectbox("Sex", ["female", "male"])
        age = st.slider("Age", 0, 80, 25)
        sibsp = st.number_input("Siblings / spouses aboard", min_value=0, max_value=10, value=0, step=1)
    with right:
        parch = st.number_input("Parents / children aboard", min_value=0, max_value=10, value=0, step=1)
        fare = st.number_input("Ticket fare", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
        embarked = st.selectbox("Port of embarkation", ["S", "C", "Q"], format_func=lambda x: {"S":"Southampton", "C":"Cherbourg", "Q":"Queenstown"}[x])
        st.caption("S = Southampton · C = Cherbourg · Q = Queenstown")

    if st.button("Predict Survival", type="primary", use_container_width=True):
        passenger = pd.DataFrame([{
            "Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
            "Parch": parch, "Fare": fare, "Embarked": embarked
        }], columns=FEATURES)
        prediction = int(model.predict(passenger)[0])
        probabilities = model.predict_proba(passenger)[0]
        survival_probability = float(probabilities[list(model.named_steps["classifier"].classes_).index(1)])
        if prediction == 1:
            st.success("Prediction: This passenger is more likely to have SURVIVED.")
        else:
            st.warning("Prediction: This passenger is more likely to have NOT SURVIVED.")
        st.metric("Estimated survival probability", f"{survival_probability:.1%}")
        st.progress(survival_probability)
        st.caption("This is a statistical estimate from historical data, not a certainty.")

with explore_tab:
    st.subheader("Dataset overview")
    st.write("Preview of the Titanic passenger records used to train the model.")
    st.dataframe(data.head(20), use_container_width=True)
    a, b = st.columns(2)
    with a:
        st.write("**Survival counts**")
        st.bar_chart(data["Survived"].value_counts().sort_index().rename(index={0:"Did not survive", 1:"Survived"}))
    with b:
        st.write("**Missing values in selected features**")
        missing_counts = data[FEATURES].isna().sum()
        st.bar_chart(missing_counts[missing_counts > 0])

with performance_tab:
    st.subheader("Evaluation on the test set")
    st.write(f"Accuracy: **{accuracy:.1%}**")
    st.write("**Confusion matrix** (rows = actual, columns = predicted)")
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    st.dataframe(pd.DataFrame(cm, index=["Actual: Did not survive", "Actual: Survived"], columns=["Predicted: Did not survive", "Predicted: Survived"]), use_container_width=True)
    report = artifact["classification_report"]
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

st.divider()
st.caption("Titanic Survival Prediction · Built with Python, Pandas, Scikit-learn and Streamlit")
