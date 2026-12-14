from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: pd.Series
    numeric_features: list[str]
    categorical_features: list[str]


ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]
ADULT_NUMERIC = [
    "age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week",
]


def _finish(name: str, frame: pd.DataFrame, target: str) -> Dataset:
    y = frame.pop(target)
    X = frame.copy()
    for col in X.columns:
        if pd.api.types.is_object_dtype(X[col]) or isinstance(X[col].dtype, pd.StringDtype):
            X[col] = X[col].map(lambda value: value.strip() if isinstance(value, str) else value)
            X[col] = X[col].replace("?", np.nan)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [col for col in X.columns if col not in numeric]
    y = y.astype(str).str.strip()
    if y.isna().any() or X.shape[1] == 0:
        raise ValueError(f"{name}: invalid target or no predictors")
    return Dataset(name=name, X=X.reset_index(drop=True), y=y.reset_index(drop=True),
                   numeric_features=numeric, categorical_features=categorical)


def load_adult(root: Path) -> Dataset:
    folder = root / "adult"
    frames = []
    for filename in ("adult.data", "adult.test"):
        frame = pd.read_csv(folder / filename, header=None, skipinitialspace=True,
                            comment="|", skip_blank_lines=True)
        if frame.shape[1] != len(ADULT_COLUMNS):
            raise ValueError(f"Unexpected Adult shape in {filename}: {frame.shape}")
        frame.columns = ADULT_COLUMNS
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    for col in ADULT_NUMERIC:
        frame[col] = pd.to_numeric(frame[col].astype(str).str.strip(), errors="coerce")
    frame["income"] = frame["income"].astype(str).str.strip().str.rstrip(".")
    return _finish("Adult", frame, "income")


def load_breast_cancer(root: Path) -> Dataset:
    path = root / "breast+cancer+wisconsin+diagnostic" / "wdbc.data"
    columns = ["id", "diagnosis"] + [f"feature_{i:02d}" for i in range(1, 31)]
    frame = pd.read_csv(path, header=None, names=columns)
    frame = frame.drop(columns="id")
    return _finish("Breast Cancer Wisconsin", frame, "diagnosis")


def load_red_wine(root: Path) -> Dataset:
    path = root / "wine+quality" / "winequality-red.csv"
    frame = pd.read_csv(path, sep=";")
    frame["quality"] = (pd.to_numeric(frame["quality"]) >= 6).map({True: ">=6", False: "<6"})
    return _finish("Red Wine Quality", frame, "quality")


def load_dry_bean(root: Path) -> Dataset:
    path = root / "dry+bean+dataset" / "DryBeanDataset" / "Dry_Bean_Dataset.arff"
    attributes: list[str] = []
    records: list[list[str]] = []
    in_data = False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            if stripped.lower().startswith("@attribute"):
                attributes.append(stripped.split()[1].strip("'\""))
            elif stripped.lower() == "@data":
                in_data = True
            elif in_data:
                records.append(next(csv.reader([stripped])))
    frame = pd.DataFrame(records, columns=attributes)
    target = "Class" if "Class" in frame else "class"
    for col in frame.columns:
        if col != target:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return _finish("Dry Bean", frame, target)


def load_all(root: Path) -> dict[str, Dataset]:
    datasets = [load_breast_cancer(root), load_red_wine(root), load_dry_bean(root), load_adult(root)]
    return {ds.name: ds for ds in datasets}


def dataset_audit(datasets: dict[str, Dataset]) -> pd.DataFrame:
    rows = []
    for ds in datasets.values():
        groups = pd.util.hash_pandas_object(ds.X, index=False)
        normalized = ds.X.copy()
        for col in normalized.columns:
            normalized[col] = normalized[col].astype("string").fillna("__NATURAL_MISSING__")
        grouped = normalized.assign(__target__=ds.y).groupby(list(normalized.columns), dropna=False)["__target__"].nunique()
        rows.append({
            "dataset": ds.name,
            "rows": int(len(ds.X)),
            "predictors": int(ds.X.shape[1]),
            "numeric_predictors": int(len(ds.numeric_features)),
            "categorical_predictors": int(len(ds.categorical_features)),
            "preexisting_missing_cells": int(ds.X.isna().sum().sum()),
            "duplicate_feature_rows_grouped": int(ds.X.duplicated().sum()),
            "unique_feature_groups": int(groups.nunique()),
            "feature_groups_with_conflicting_labels": int((grouped > 1).sum()),
            "target_classes": int(ds.y.nunique()),
            "target_distribution": "; ".join(
                f"{label}={count}" for label, count in ds.y.value_counts().sort_index().items()
            ),
        })
    return pd.DataFrame(rows)


def make_splits(X: pd.DataFrame, y: pd.Series, *, seed: int,
                n_splits: int, n_repeats: int, pilot: bool):
    """Create stratified group folds so identical predictor rows never cross folds."""
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy(dtype=np.uint64)
    if pilot:
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        train, test = next(splitter.split(X, y, groups=groups))
        return [(0, train, test)]
    folds = []
    for repeat in range(n_repeats):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                        random_state=seed + repeat)
        for fold, (train, test) in enumerate(splitter.split(X, y, groups=groups)):
            folds.append((repeat * n_splits + fold, train, test))
    return folds
