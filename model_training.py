from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import joblib


def train_model(X, y, save_path="model.pkl"):
    model = LogisticRegression(max_iter=500, C=0.1)

    # 5-фолдовая стратифицированная кросс-валидация
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Предсказания на всей выборке (каждый объект предсказывается только на фолде, где он был в тесте)
    preds = cross_val_predict(model, X, y, cv=cv)

    # Для ROC AUC нужно вероятности
    try:
        proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    except Exception:
        proba = None

    # Обучаем финальную модель на всех данных и сохраняем
    model.fit(X, y)
    joblib.dump(model, save_path)

    return model, preds, proba
