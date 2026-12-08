"""Train and save the Titanic survival prediction pipeline."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "titanic.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
NUMERIC_FEATURES = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_FEATURES = ["Sex", "Embarked"]


def main():
    data = pd.read_csv(DATA_PATH)
    data = data[FEATURES + ["Survived"]].copy()
    data["Survived"] = pd.to_numeric(data["Survived"], errors="coerce")
    data = data.dropna(subset=["Survived"])
    data["Survived"] = data["Survived"].astype(int)
    X, y = data[FEATURES], data["Survived"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced"
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    artifact = {
        "model": model,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "y_test": y_test.tolist(),
        "predictions": predictions.tolist(),
        "features": FEATURES,
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved trained model to: {MODEL_PATH}")
    print(f"Test accuracy: {artifact['accuracy']:.2%}")
    print(f"Training rows: {artifact['training_rows']} | Test rows: {artifact['test_rows']}")


if __name__ == "__main__":
    main()
