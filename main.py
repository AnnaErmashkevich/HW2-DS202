import pandas as pd
from data_loader import load_data
from data_processing import missing_report, fill_missing, drop_high_corr
from model_training import train_model
from evaluation import evaluate
from visualization import (
    plot_target_distribution,
    plot_corr_with_target,
    plot_feature_importance,
    plot_feature_vs_target,
)


DATA_PATH = "divorce_data.csv"

def main():
    df = load_data(DATA_PATH)
    print(f"Успешно загружено: {df.shape[0]} строк и {df.shape[1]} столбцов")
    print("Пропуски (кратко):")
    print(missing_report(df).head(10))

    df = fill_missing(df, strategy="median")

    if "Divorce" not in df.columns:
        raise RuntimeError("В датафрейме нет столбца 'Divorce' (целевой).")
    X = df.drop(columns=["Divorce"])
    y = df["Divorce"]

    # Удаление сильно коррелирующих признаков
    X, dropped = drop_high_corr(X, threshold=0.9)
    print("Удалены признаки:", dropped)

    model, cv_preds, cv_proba = train_model(X, y)
    metrics = evaluate(y, cv_preds, cv_proba)

    plot_target_distribution(y)
    plot_corr_with_target(df)

    try:
        plot_feature_importance(model, X)
    except Exception as e:
        print("Не удалось показать важность признаков:", e)

    corr_with_target = df.corr()["Divorce"].drop("Divorce")
    top5 = corr_with_target.abs().sort_values(ascending=False).head(5).index.tolist()
    print("Топ-5 признаков по абсолютной корреляции с Divorce:", top5)
    for feat in top5:
        plot_feature_vs_target(df, feat, target="Divorce")


if __name__ == "__main__":
    main()
