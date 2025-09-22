import joblib
import pandas as pd

def load_model(path="model.pkl"):
    return joblib.load(path)

def make_predictions(model, X):
    preds = model.predict(X)
    return pd.Series(preds, name="предсказание")
