from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_loading import load_all, make_splits
from experiment import _imputation_scores, _seed
from imputers import make_imputer
from missingness import make_mask
from models import fit_predict, score_predictions


ABLATION_DATASETS = ["Breast Cancer Wisconsin", "Adult"]
ABLATION_MECHANISMS = ["MCAR", "MNAR_logistic"]
ABLATION_RATE = 0.3
ABLATION_MODELS = ["logistic_regression", "random_forest"]


def _append(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8")


def _contains(path: Path, key: dict[str, object]) -> bool:
    if not path.exists():
        return False
    try:
        frame = pd.read_csv(path)
        subset = frame
        for column, value in key.items():
            if column not in subset:
                return False
            subset = subset[subset[column].eq(value)]
        return not subset.empty
    except Exception:
        return False


def _folds(X: pd.DataFrame, y: pd.Series, config: dict[str, object], pilot: bool):
    return make_splits(X, y, seed=int(config["seed"]),
                       n_splits=int(config["n_splits"]),
                       n_repeats=int(config["n_repeats"]), pilot=pilot)


def _condition_masks(ds, x_train, x_test, mechanism, rate, seed):
    x_train_m, train_meta = make_mask(x_train, rate=rate, mechanism=mechanism, seed=seed,
                                      dataset_name=ds.name, numeric_features=ds.numeric_features,
                                      reference=x_train)
    x_test_m, test_meta = make_mask(x_test, rate=rate, mechanism=mechanism, seed=seed + 1,
                                    dataset_name=ds.name, numeric_features=ds.numeric_features,
                                    reference=x_train)
    train_meta["mechanism"] = mechanism
    test_meta["mechanism"] = mechanism
    return x_train_m, x_test_m, train_meta, test_meta


def _add_indicators(x_train: pd.DataFrame, x_test: pd.DataFrame,
                    masked_train: pd.DataFrame, masked_test: pd.DataFrame,
                    numeric_features: list[str], categorical_features: list[str]):
    train = x_train.copy()
    test = x_test.copy()
    indicators = [f"missing__{col}" for col in masked_train.columns]
    for col, indicator in zip(masked_train.columns, indicators):
        train[indicator] = masked_train[col].isna().astype(float).to_numpy()
        test[indicator] = masked_test[col].isna().astype(float).to_numpy()
    return train, test, numeric_features + indicators, categorical_features


def _run_indicator_ablation(root: Path, config: dict[str, object], pilot: bool, output: Path):
    datasets = load_all(root)
    names = ABLATION_DATASETS
    mechanisms = ["MNAR_logistic"] if pilot else ABLATION_MECHANISMS
    imputer_names = ["mean_mode"] if pilot else ["mean_mode", "missforest"]
    for d_idx, name in enumerate(names):
        ds = datasets[name]
        for fold_id, train_idx, test_idx in _folds(ds.X, ds.y, config, pilot):
            x_train = ds.X.iloc[train_idx].reset_index(drop=True)
            x_test = ds.X.iloc[test_idx].reset_index(drop=True)
            y_train = ds.y.iloc[train_idx].reset_index(drop=True)
            y_test = ds.y.iloc[test_idx].reset_index(drop=True)
            for m_idx, mechanism in enumerate(mechanisms):
                masked_train, masked_test, train_meta, test_meta = _condition_masks(
                    ds, x_train, x_test, mechanism, ABLATION_RATE,
                    _seed(config, d_idx, fold_id, 22, m_idx),
                )
                test_mask = x_test.notna() & masked_test.isna()
                for i_idx, imputer_name in enumerate(imputer_names):
                    imputer = make_imputer(imputer_name, ds.numeric_features,
                                           seed=_seed(config, d_idx, fold_id, 23, i_idx), config=config)
                    t0 = time.perf_counter()
                    imputer.fit(masked_train)
                    fit_s = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    filled_train = imputer.transform(masked_train)
                    filled_test = imputer.transform(masked_test)
                    transform_s = time.perf_counter() - t1
                    quality = _imputation_scores(x_test, filled_test, test_mask,
                                                 ds.numeric_features, x_train)
                    for with_indicators in [False, True]:
                        if with_indicators:
                            train_features, test_features, num, cat = _add_indicators(
                                filled_train, filled_test, masked_train, masked_test,
                                ds.numeric_features, ds.categorical_features,
                            )
                        else:
                            train_features, test_features = filled_train, filled_test
                            num, cat = ds.numeric_features, ds.categorical_features
                        for model in ABLATION_MODELS:
                            row_key = {"dataset": name, "fold": fold_id, "mechanism": mechanism,
                                       "rate": ABLATION_RATE, "imputer": imputer_name,
                                       "model": model, "indicators": with_indicators}
                            if _contains(output / "indicator_ablation.csv", row_key):
                                continue
                            seed = _seed(config, d_idx, fold_id, 24, i_idx, int(with_indicators))
                            prediction, probability, fit_model_s, predict_s = fit_predict(
                                model, train_features, y_train, test_features,
                                numeric_features=num, categorical_features=cat, seed=seed, config=config,
                            )
                            row = {"dataset": name, "fold": fold_id, "mechanism": mechanism,
                                   "rate": ABLATION_RATE, "imputer": imputer_name,
                                   "model": model, "indicators": with_indicators,
                                   **score_predictions(y_test, prediction, probability),
                                   **quality, "imputer_fit_seconds": fit_s,
                                   "imputer_transform_seconds": transform_s,
                                   "model_fit_seconds": fit_model_s,
                                   "prediction_seconds": predict_s,
                                   "status": "ok"}
                            _append(output / "indicator_ablation.csv", row)
                print(f"[indicators] {name} | fold {fold_id} | {mechanism} | {ABLATION_RATE:.0%}", flush=True)


def _run_mice_ablation(root: Path, config: dict[str, object], pilot: bool, output: Path):
    datasets = load_all(root)
    mechanisms = ["MNAR_logistic"] if pilot else ABLATION_MECHANISMS
    n_imputations = int(config.get("mice_imputations", 5))
    if pilot:
        n_imputations = min(n_imputations, 2)
    for d_idx, name in enumerate(ABLATION_DATASETS):
        ds = datasets[name]
        for fold_id, train_idx, test_idx in _folds(ds.X, ds.y, config, pilot):
            x_train = ds.X.iloc[train_idx].reset_index(drop=True)
            x_test = ds.X.iloc[test_idx].reset_index(drop=True)
            y_train = ds.y.iloc[train_idx].reset_index(drop=True)
            y_test = ds.y.iloc[test_idx].reset_index(drop=True)
            for m_idx, mechanism in enumerate(mechanisms):
                result_key = {"dataset": name, "fold": fold_id, "mechanism": mechanism,
                              "rate": ABLATION_RATE, "imputer": "mice_multiple"}
                if all(_contains(output / "mice_ablation.csv", {**result_key, "model": model})
                       for model in ABLATION_MODELS) and _contains(
                           output / "mice_ablation_quality.csv", result_key):
                    continue
                masked_train, masked_test, train_meta, test_meta = _condition_masks(
                    ds, x_train, x_test, mechanism, ABLATION_RATE,
                    _seed(config, d_idx, fold_id, 32, m_idx),
                )
                test_mask = x_test.notna() & masked_test.isna()
                probabilities_by_model = {model: [] for model in ABLATION_MODELS}
                model_fit_seconds = {model: [] for model in ABLATION_MODELS}
                prediction_seconds = {model: [] for model in ABLATION_MODELS}
                fit_seconds: list[float] = []
                transform_seconds: list[float] = []
                quality_rows: list[dict[str, float]] = []
                for imputation_id in range(n_imputations):
                    seed = _seed(config, d_idx, fold_id, 33, m_idx, imputation_id)
                    imputer = make_imputer("mice_multiple", ds.numeric_features,
                                           seed=seed, config=config)
                    t0 = time.perf_counter()
                    imputer.fit(masked_train)
                    fit_seconds.append(time.perf_counter() - t0)
                    t1 = time.perf_counter()
                    filled_train = imputer.transform(masked_train)
                    filled_test = imputer.transform(masked_test)
                    transform_seconds.append(time.perf_counter() - t1)
                    quality_rows.append(_imputation_scores(x_test, filled_test, test_mask,
                                                           ds.numeric_features, x_train))
                    for model in ABLATION_MODELS:
                        prediction, probability, model_s, predict_s = fit_predict(
                            model, filled_train, y_train, filled_test,
                            numeric_features=ds.numeric_features,
                            categorical_features=ds.categorical_features,
                            seed=_seed(config, d_idx, fold_id, 34, imputation_id), config=config,
                        )
                        probabilities_by_model[model].append(probability)
                        model_fit_seconds[model].append(model_s)
                        prediction_seconds[model].append(predict_s)
                quality = pd.DataFrame(quality_rows).mean(numeric_only=True).to_dict()
                if not _contains(output / "mice_ablation_quality.csv", result_key):
                    _append(output / "mice_ablation_quality.csv", {
                        **result_key, "imputations": n_imputations, **quality,
                    })
                for model in ABLATION_MODELS:
                    if _contains(output / "mice_ablation.csv", {**result_key, "model": model}):
                        continue
                    mean_probability = np.mean(probabilities_by_model[model], axis=0)
                    classes = np.sort(y_train.unique())
                    prediction = classes[mean_probability.argmax(axis=1)]
                    row = {"dataset": name, "fold": fold_id, "mechanism": mechanism,
                           "rate": ABLATION_RATE, "imputer": "mice_multiple",
                           "model": model, "imputations": n_imputations,
                           **score_predictions(y_test, prediction, mean_probability),
                           "imputer_fit_seconds": float(np.sum(fit_seconds)),
                           "imputer_transform_seconds": float(np.sum(transform_seconds)),
                           "model_fit_seconds": float(np.sum(model_fit_seconds[model])),
                           "prediction_seconds": float(np.sum(prediction_seconds[model])),
                           "status": "ok"}
                    _append(output / "mice_ablation.csv", row)
                print(f"[mice] {name} | fold {fold_id} | {mechanism} | {n_imputations} completions", flush=True)


def run_ablations(root: Path, config: dict[str, object], *, pilot: bool = False) -> Path:
    output = root / "missing_data_research" / "outputs" / "ablations"
    for name in ["logs", "tables", "figures"]:
        (output / name).mkdir(parents=True, exist_ok=True)
    _run_indicator_ablation(root, config, pilot, output)
    _run_mice_ablation(root, config, pilot, output)
    return output
