from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import numpy as np
import pandas as pd


def train_model(X, y, model_type='linear', stratify=False):
    """
    Обучение модели регрессии со стратификацией

    Parameters:
    X - признаки
    y - целевая переменная
    model_type - тип модели ('linear' или 'forest')
    stratify - использовать стратификацию (только для регрессии)
    """
    # Если нужна стратификация, разбиваем y на группы
    stratify_labels = None
    if stratify:
        stratify_labels = pd.qcut(y, q=4, labels=False)  # Разбиваем на 4 группы по квантилям

    # Разделение на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_labels
    )

    # Выбор модели
    if model_type == 'linear':
        model = LinearRegression()
    elif model_type == 'forest':
        model = RandomForestRegressor(random_state=42)
    else:
        raise ValueError("model_type должен быть 'linear' или 'forest'")

    # Обучение модели
    model.fit(X_train, y_train)

    # Предсказания
    predictions = model.predict(X_test)

    # Метрики
    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    print(f"Оценка модели ({model_type}):")
    print(f"  MSE: {mse:.2f}")
    print(f"  MAE: {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  R²: {r2:.2f}")

    return model, X_test, y_test, predictions


def save_model(model, filename):
    """Сохранение обученной модели"""
    joblib.dump(model, filename)
    print(f"Модель сохранена: {filename}")


def load_model(filename):
    """Загрузка обученной модели"""
    model = joblib.load(filename)
    print(f"Модель загружена: {filename}")
    return model


def predict_new_data(model, new_data):
    """Предсказание на новых данных"""
    predictions = model.predict(new_data)
    print(f"Сделано предсказаний: {len(predictions)}")
    return predictions