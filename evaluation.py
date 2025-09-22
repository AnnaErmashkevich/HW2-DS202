from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

def evaluate(y_true, y_pred, y_proba=None):
    metrics = {}
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
    metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
    metrics["f1"] = f1_score(y_true, y_pred, zero_division=0)

    if y_proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except Exception:
            metrics["roc_auc"] = None

    print("Метрики (по кросс-валидации):")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}" if v is not None else f"{k}: ошибка вычисления")

    print("\nОтчет по классам:")
    print(classification_report(y_true, y_pred, zero_division=0))

    print("Матрица ошибок:")
    print(confusion_matrix(y_true, y_pred))

    return metrics
