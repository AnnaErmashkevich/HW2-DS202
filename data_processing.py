import pandas as pd
import numpy as np

def count_missing(df):
    return df.isna().sum()

def missing_report(df):
    total = len(df)
    rep = pd.DataFrame({
        "пропущено": df.isna().sum(),
        "процент": (df.isna().sum() / total * 100).round(2)
    })
    return rep

def fill_missing(df, strategy="mean"):
    new_df = df.copy()
    for col in new_df.columns:
        if new_df[col].isna().sum() > 0:
            if strategy == "mean":
                new_df[col] = new_df[col].fillna(new_df[col].mean())
            elif strategy == "median":
                new_df[col] = new_df[col].fillna(new_df[col].median())
            elif strategy == "mode":
                new_df[col] = new_df[col].fillna(new_df[col].mode()[0])
    return new_df

def drop_high_corr(df, threshold=0.9):
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    return df.drop(columns=to_drop), to_drop
