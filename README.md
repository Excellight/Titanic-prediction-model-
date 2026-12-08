# Titanic Survival Prediction

A Streamlit machine-learning application that uses a separately trained Random Forest pipeline to predict passenger survival.

## Project files
- `titanic.csv` — Titanic training dataset.
- `train_model.py` — data preparation, preprocessing pipeline, model training, evaluation, and model export.
- `model.pkl` — saved, trained Scikit-learn pipeline and evaluation metadata.
- `app.py` — Streamlit frontend that loads `model.pkl` and makes predictions.
- `requirements.txt` — Python dependencies.

## How the model was built
The training script selects passenger class, sex, age, siblings/spouses, parents/children, fare, and embarkation port. It imputes missing numerical values with the median and missing categorical values with the most frequent value, scales numerical features, one-hot encodes categorical features, and trains a Random Forest classifier. The preprocessing and classifier are saved together in `model.pkl` so the same transformations are used at prediction time.

The saved model was trained using an 80/20 stratified train/test split with random state 42. The reported test accuracy is stored in the model artifact.

## Deploy on Streamlit Community Cloud
1. Upload all five project files (`app.py`, `model.pkl`, `titanic.csv`, `requirements.txt`, and `train_model.py`) to the root of your GitHub repository.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Create an app, select your repository and branch, and set the main file path to `app.py`.
4. Deploy. The app loads the saved model; it does not retrain the model every time it starts.

## Retrain the model
If the dataset or training process changes, run `python train_model.py` in an environment with the listed dependencies. Commit the newly generated `model.pkl` to GitHub before redeploying.
