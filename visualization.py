import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd


def plot_target_distribution(y):
    sns.countplot(x=y)
    plt.title("Распределение целевого признака (Divorce)")
    plt.xlabel("Divorce (0 = нет, 1 = да)")
    plt.ylabel("Количество")
    plt.show()


def plot_feature_vs_target(df, feature, target="Divorce"):
    sns.boxplot(x=target, y=feature, data=df)
    plt.title(f"Распределение {feature} по классам {target}")
    plt.show()


def plot_corr_with_target(df, target="Divorce"):
    corr = df.corr()[target].drop(target)
    corr.sort_values(ascending=False).plot(kind="bar", figsize=(12, 5))
    plt.title("Корреляция признаков с Divorce")
    plt.ylabel("Корреляция")
    plt.show()


def plot_feature_importance(model, X):
    importance = pd.Series(model.coef_[0], index=X.columns)
    importance.sort_values().plot(kind="barh", figsize=(10, 12))
    plt.title("Важность признаков (LogReg коэффициенты)")
    plt.xlabel("Вес коэффициента")
    plt.ylabel("Признак")
    plt.show()
