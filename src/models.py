from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, f1_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


def _prepare_categories(X: pd.DataFrame, categorical_features: list[str]) -> pd.DataFrame:
    out = X.copy()
    for col in categorical_features:
        out[col] = out[col].astype(object).where(out[col].notna(), "__NATURAL_OR_SIMULATED_MISSING__")
        out[col] = out[col].astype(str)
    return out


def _model(model_name: str, n_classes: int, seed: int, config: dict[str, object]):
    if model_name == "logistic_regression":
        return LogisticRegression(alpha=1.0, max_iter=1200, solver="lbfgs", random_state=seed)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(config.get("forest_n_estimators", 120)),
            min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=1,
            random_state=seed,
        )
    if model_name == "xgboost":
        objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
        kwargs = dict(
            n_estimators=int(config.get("xgb_n_estimators", 150)), max_depth=6,
            learning_rate=0.08, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=1.0, tree_method="hist", n_jobs=1, random_state=seed,
            objective=objective, eval_metric="logloss" if n_classes == 2 else "mlogloss",
        )
        if n_classes > 2:
            kwargs["num_class"] = n_classes
        return XGBClassifier(**kwargs)
    raise ValueError(f"Unknown predictive model: {model_name}")


def fit_predict(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    *,
    numeric_features: list[str],
    categorical_features: list[str],
    seed: int,
    config: dict[str, object],
    native_nan: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit fold-local preprocessing/model and return labels, probabilities, times."""
    if native_nan and model_name != "xgboost":
        raise ValueError("Native missing-value mode is only defined for XGBoost")
    encoder = LabelEncoder().fit(y_train)
    y_encoded = encoder.transform(y_train)
    train = _prepare_categories(X_train, categorical_features)
    test = _prepare_categories(X_test, categorical_features)
    numeric_transformer = "passthrough" if native_nan or model_name != "logistic_regression" else StandardScaler()
    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_transformer, numeric_features))
    if categorical_features:
        categorical_transformer = Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("categorical", categorical_transformer, categorical_features))
    preprocessor = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)
    estimator = _model(model_name, len(encoder.classes_), seed, config)
    pipeline = Pipeline([("preprocess", preprocessor), ("model", estimator)])
    t0 = time.perf_counter()
    pipeline.fit(train, y_encoded)
    fit_seconds = time.perf_counter() - t0
    t1 = time.perf_counter()
    probabilities = pipeline.predict_proba(test)
    prediction = probabilities.argmax(axis=1)
    predict_seconds = time.perf_counter() - t1
    return encoder.inverse_transform(prediction), probabilities, fit_seconds, predict_seconds


def score_predictions(y_true: pd.Series, y_pred: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    encoder = LabelEncoder().fit(y_true)
    y = encoder.transform(y_true)
    pred = encoder.transform(pd.Series(y_pred))
    scores = {
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }
    try:
        if probabilities.shape[1] == 2:
            scores["roc_auc_ovr"] = float(roc_auc_score(y, probabilities[:, 1]))
        else:
            scores["roc_auc_ovr"] = float(roc_auc_score(y, probabilities, multi_class="ovr", average="macro"))
    except ValueError:
        scores["roc_auc_ovr"] = float("nan")
    return scores
