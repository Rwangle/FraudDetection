"""
CatBoost fraud model (ISyE 7406 final project, Group 53)

Trains CatBoost on the three datasets from the project and scores each one
with PR-AUC, first on a held-out 20% and then with 5-fold cross-validation.

This code comes from the appendix of the project report. It expects three
cleaned CSV files in the same folder:

    01_transaction_full_clean.csv        all transactions
    02_transaction_subset_clean.csv      only rows that have identity data
    03_merged_with_identity_clean.csv    the same rows plus identity features

Cleaning is light: missing categories become "missing" and missing numbers
are filled with the mean. CatBoost handles categories without encoding.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

DATASETS = {
    "Full transactions": "01_transaction_full_clean.csv",
    "Transaction subset": "02_transaction_subset_clean.csv",
    "Transactions + identity": "03_merged_with_identity_clean.csv",
}


def split_data(df):
    X = df.drop(columns=["isFraud"])
    y = df["isFraud"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def get_cat_features(X):
    return X.select_dtypes(include=["object", "category"]).columns.tolist()


def train_catboost(X_train, X_test, y_train, y_test, name):
    cat_features = get_cat_features(X_train)
    X_train[cat_features] = X_train[cat_features].fillna("missing")
    X_test[cat_features] = X_test[cat_features].fillna("missing")

    model = CatBoostClassifier(
        iterations=3000, learning_rate=0.03, depth=9,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        eval_metric="AUC", random_seed=42, logging_level="Silent",
        early_stopping_rounds=150, cat_features=cat_features, thread_count=-1,
    )
    model.fit(X_train, y_train, eval_set=(X_test, y_test), use_best_model=True, verbose=False)

    pred = model.predict_proba(X_test)[:, 1]
    score = average_precision_score(y_test, pred)
    print(f"{name}: hold-out PR-AUC {score:.4f}")
    return score, model


def cv_catboost(df, name):
    X = df.drop(columns=["isFraud"])
    y = df["isFraud"]
    cat_features = get_cat_features(X)
    X[cat_features] = X[cat_features].fillna("missing")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        model = CatBoostClassifier(
            iterations=2000, learning_rate=0.03, depth=9,
            scale_pos_weight=(y.iloc[tr_idx] == 0).sum() / (y.iloc[tr_idx] == 1).sum(),
            random_seed=42, logging_level="Silent", early_stopping_rounds=150,
            cat_features=cat_features, thread_count=-1,
        )
        model.fit(
            X.iloc[tr_idx], y.iloc[tr_idx],
            eval_set=(X.iloc[val_idx], y.iloc[val_idx]),
            use_best_model=True, verbose=False,
        )
        pred = model.predict_proba(X.iloc[val_idx])[:, 1]
        score = average_precision_score(y.iloc[val_idx], pred)
        scores.append(score)
        print(f"  Fold {fold}: {score:.4f}")

    mean_score, std_score = np.mean(scores), np.std(scores)
    print(f"{name}: 5-fold PR-AUC {mean_score:.4f} ± {std_score:.4f}")
    return mean_score, std_score


if __name__ == "__main__":
    for name, path in DATASETS.items():
        df = pd.read_csv(path)
        train_catboost(*split_data(df), name)
        cv_catboost(df, name)
