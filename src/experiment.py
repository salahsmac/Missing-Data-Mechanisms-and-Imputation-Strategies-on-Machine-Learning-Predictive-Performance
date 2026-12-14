from __future__ import annotations

import csv
import json
import logging
import math
import os
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from data_loading import Dataset, dataset_audit, load_all, make_splits
from imputers import make_imputer
from missingness import make_mask
from models import fit_predict, score_predictions


MAIN_MODELS = ["logistic_regression", "random_forest", "xgboost"]
_DONE_CACHE: dict[Path, set[tuple[object, ...]]] = {}
EXCLUDED_METHODS = {
    "hyperimpute": "Current plugin transform() refits on the supplied matrix, which would fit on held-out predictors.",
}
SCORE_COLUMNS = ["run_mode", "dataset", "fold", "mechanism", "rate", "imputer", "model",
                 "macro_f1", "balanced_accuracy", "roc_auc_ovr", "imputer_fit_seconds",
                 "imputer_transform_seconds", "model_fit_seconds", "prediction_seconds", "total_seconds",
                 "native_nan", "indicator_ablation", "train_realized_rate", "test_realized_rate",
                 "reference_imputation", "status"]
QUALITY_COLUMNS = ["run_mode", "dataset", "fold", "mechanism", "rate", "imputer", "model",
                   "numeric_masked_cells_scored", "categorical_masked_cells_scored", "categorical_accuracy",
                   "numeric_mae", "numeric_rmse", "numeric_nrmse", "fit_seconds", "transform_seconds",
                   "train_synthetic_cells", "test_synthetic_cells", "test_realized_rate", "status"]
ERROR_COLUMNS = ["run_mode", "dataset", "fold", "imputer", "model", "error", "traceback"]
INDICATOR_COLUMNS = ["dataset", "fold", "mechanism", "rate", "imputer", "model", "indicators",
                     "macro_f1", "balanced_accuracy", "roc_auc_ovr", "numeric_masked_cells_scored",
                     "categorical_masked_cells_scored", "categorical_accuracy", "numeric_mae",
                     "numeric_rmse", "numeric_nrmse", "imputer_fit_seconds", "imputer_transform_seconds",
                     "model_fit_seconds", "prediction_seconds", "status"]
MICE_COLUMNS = ["dataset", "fold", "mechanism", "rate", "imputer", "model", "imputations",
                "macro_f1", "balanced_accuracy", "roc_auc_ovr", "imputer_fit_seconds",
                "imputer_transform_seconds", "model_fit_seconds", "prediction_seconds", "status"]
MICE_QUALITY_COLUMNS = ["dataset", "fold", "mechanism", "rate", "imputer", "imputations",
                        "numeric_masked_cells_scored", "categorical_masked_cells_scored",
                        "categorical_accuracy", "numeric_mae", "numeric_rmse", "numeric_nrmse"]
FILE_SCHEMAS = {
    "pilot_scores.csv": SCORE_COLUMNS, "full_scores.csv": SCORE_COLUMNS,
    "pilot_imputation_quality.csv": QUALITY_COLUMNS, "full_imputation_quality.csv": QUALITY_COLUMNS,
    "errors.csv": ERROR_COLUMNS, "indicator_ablation.csv": INDICATOR_COLUMNS,
    "mice_ablation.csv": MICE_COLUMNS, "mice_ablation_quality.csv": MICE_QUALITY_COLUMNS,
}


def _append_csv(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = FILE_SCHEMAS.get(path.name)
    if schema is None and path.name.endswith("_scores.csv"):
        schema = SCORE_COLUMNS
    elif schema is None and path.name.endswith("_imputation_quality.csv"):
        schema = QUALITY_COLUMNS
    elif schema is None:
        schema = list(row)
    extras = set(row) - set(schema)
    if extras:
        raise ValueError(f"Unexpected columns for {path.name}: {sorted(extras)}")
    exists = path.exists()
    if exists:
        with path.open("r", newline="", encoding="utf-8") as handle:
            header = next(csv.reader(handle), [])
        if header != schema:
            raise ValueError(f"CSV schema mismatch in {path}; expected {schema}, found {header}")
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=schema, extrasaction="raise")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _folds(ds: Dataset, config: dict[str, object], pilot: bool):
    return make_splits(ds.X, ds.y, seed=int(config["seed"]),
                       n_splits=int(config["n_splits"]),
                       n_repeats=int(config["n_repeats"]), pilot=pilot)


def _seed(config: dict[str, object], *parts: int) -> int:
    value = int(config["seed"])
    for part in parts:
        value = (value * 1_000_003 + int(part) * 97_409) % (2**32 - 1)
    return value


def _imputation_scores(truth: pd.DataFrame, predicted: pd.DataFrame, mask: pd.DataFrame,
                       numeric_features: list[str], train_truth: pd.DataFrame) -> dict[str, float]:
    numeric_abs_errors: list[float] = []
    numeric_squared_errors: list[float] = []
    normalized_rmse: list[float] = []
    categorical_correct = 0
    categorical_count = 0
    for col in truth.columns:
        indices = mask[col].to_numpy(dtype=bool)
        if not indices.any():
            continue
        actual = truth.loc[indices, col].to_numpy()
        estimate = predicted.loc[indices, col].to_numpy()
        if col in numeric_features:
            valid = pd.notna(actual) & pd.notna(estimate)
            if valid.any():
                error = estimate[valid].astype(float) - actual[valid].astype(float)
                numeric_abs_errors.extend(np.abs(error).tolist())
                numeric_squared_errors.extend((error**2).tolist())
                train_values = pd.to_numeric(train_truth[col], errors="coerce").dropna()
                width = float(train_values.quantile(0.95) - train_values.quantile(0.05)) if len(train_values) else 1.0
                if width <= 0:
                    width = float(train_values.std()) if len(train_values) else 1.0
                width = width or 1.0
                normalized_rmse.append(float(np.sqrt(np.mean(error**2)) / width))
        else:
            categorical_count += len(actual)
            categorical_correct += sum(str(a) == str(b) for a, b in zip(actual, estimate))
    result: dict[str, float] = {
        "numeric_masked_cells_scored": float(len(numeric_abs_errors)),
        "categorical_masked_cells_scored": float(categorical_count),
        "categorical_accuracy": float(categorical_correct / categorical_count) if categorical_count else float("nan"),
    }
    if numeric_abs_errors:
        result.update({"numeric_mae": float(np.mean(numeric_abs_errors)),
                       "numeric_rmse": float(np.sqrt(np.mean(numeric_squared_errors))),
                       "numeric_nrmse": float(np.mean(normalized_rmse))})
    else:
        result.update({"numeric_mae": float("nan"), "numeric_rmse": float("nan"), "numeric_nrmse": float("nan")})
    return result


def _mask_for_pair(ds: Dataset, X_train: pd.DataFrame, X_test: pd.DataFrame,
                   mechanism: str, rate: float, base_seed: int):
    masked_train, train_meta = make_mask(
        X_train, rate=rate, mechanism=mechanism, seed=base_seed,
        dataset_name=ds.name, numeric_features=ds.numeric_features, reference=X_train,
    )
    masked_test, test_meta = make_mask(
        X_test, rate=rate, mechanism=mechanism, seed=base_seed + 1,
        dataset_name=ds.name, numeric_features=ds.numeric_features, reference=X_train,
    )
    return masked_train, masked_test, train_meta, test_meta


def _run_baseline(ds: Dataset, fold_id: int, X_train: pd.DataFrame, y_train: pd.Series,
                  X_test: pd.DataFrame, y_test: pd.Series, config: dict[str, object],
                  run_mode: str, output_dir: Path, seed: int) -> None:
    path = output_dir / f"{run_mode}_scores.csv"
    for model_name in MAIN_MODELS:
        task_key = (ds.name, fold_id, "complete", 0.0, "complete_reference", model_name)
        if _already_done(path, run_mode, task_key):
            continue
        try:
            imputer = make_imputer("mean_mode", ds.numeric_features, seed=seed, config=config)
            t0 = time.perf_counter()
            imputer.fit(X_train)
            imputer_fit_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            X_train_filled = imputer.transform(X_train)
            X_test_filled = imputer.transform(X_test)
            imputer_transform_s = time.perf_counter() - t1
            prediction, probabilities, fit_s, predict_s = fit_predict(
                model_name, X_train_filled, y_train, X_test_filled, numeric_features=ds.numeric_features,
                categorical_features=ds.categorical_features, seed=seed, config=config,
            )
            row = _base_row(run_mode, ds, fold_id, "complete", 0.0, "complete_reference", model_name)
            row.update(score_predictions(y_test, prediction, probabilities))
            row.update({"imputer_fit_seconds": imputer_fit_s, "imputer_transform_seconds": imputer_transform_s,
                        "model_fit_seconds": fit_s, "prediction_seconds": predict_s,
                        "total_seconds": imputer_fit_s + imputer_transform_s + fit_s + predict_s,
                        "reference_imputation": "mean/mode (needed for Adult natural ? values)", "native_nan": False,
                        "indicator_ablation": False, "status": "ok"})
            _append_csv(path, row)
        except Exception as exc:
            _append_error(output_dir, run_mode, ds.name, fold_id, "complete_reference", model_name, exc)


def _already_done(path: Path, run_mode: str, task_key: tuple[object, ...]) -> bool:
    if not path.exists():
        return False
    try:
        if path not in _DONE_CACHE:
            data = pd.read_csv(path)
            keys = ["dataset", "fold", "mechanism", "rate", "imputer", "model"]
            _DONE_CACHE[path] = {
                tuple(row[key] for key in keys)
                for _, row in data[data["run_mode"].eq(run_mode)].iterrows()
                if row.get("status") == "ok"
            }
        normalized = list(task_key)
        normalized[1] = int(normalized[1])
        normalized[3] = float(normalized[3])
        return tuple(normalized) in _DONE_CACHE[path]
    except Exception:
        return False


def _base_row(run_mode: str, ds: Dataset, fold: int, mechanism: str, rate: float,
              imputer: str, model: str) -> dict[str, object]:
    return {"run_mode": run_mode, "dataset": ds.name, "fold": fold,
            "mechanism": mechanism, "rate": rate, "imputer": imputer, "model": model}


def _append_error(output_dir: Path, run_mode: str, dataset: str, fold: int,
                  imputer: str, model: str, exc: Exception) -> None:
    _append_csv(output_dir / "errors.csv", {
        "run_mode": run_mode, "dataset": dataset, "fold": fold,
        "imputer": imputer, "model": model, "error": repr(exc),
        "traceback": traceback.format_exc()[-5000:],
    })


def _run_native_xgb(ds: Dataset, fold_id: int, X_train: pd.DataFrame, y_train: pd.Series,
                    X_test: pd.DataFrame, y_test: pd.Series, config: dict[str, object],
                    run_mode: str, output_dir: Path, seed: int, mechanism: str, rate: float,
                    train_meta: dict[str, object], test_meta: dict[str, object]) -> None:
    path = output_dir / f"{run_mode}_scores.csv"
    if _already_done(path, run_mode, (ds.name, fold_id, mechanism, rate, "native_nan", "xgboost")):
        return
    try:
        prediction, probabilities, fit_s, predict_s = fit_predict(
            "xgboost", X_train, y_train, X_test, numeric_features=ds.numeric_features,
            categorical_features=ds.categorical_features, seed=seed, config=config, native_nan=True,
        )
        row = _base_row(run_mode, ds, fold_id, mechanism, rate, "native_nan", "xgboost")
        row.update(score_predictions(y_test, prediction, probabilities))
        row.update({"imputer_fit_seconds": 0.0, "imputer_transform_seconds": 0.0,
                    "model_fit_seconds": fit_s, "prediction_seconds": predict_s,
                    "total_seconds": fit_s + predict_s, "native_nan": True,
                    "indicator_ablation": False, "train_realized_rate": train_meta["realized_rate_all_predictor_cells"],
                    "test_realized_rate": test_meta["realized_rate_all_predictor_cells"],
                    "status": "ok"})
        _append_csv(path, row)
    except Exception as exc:
        _append_error(output_dir, run_mode, ds.name, fold_id, "native_nan", "xgboost", exc)


def _evaluate_imputer(ds: Dataset, fold_id: int, X_train: pd.DataFrame, y_train: pd.Series,
                      X_test: pd.DataFrame, y_test: pd.Series, truth_train: pd.DataFrame,
                      truth_test: pd.DataFrame, masked_train: pd.DataFrame, masked_test: pd.DataFrame,
                      train_mask: pd.DataFrame, test_mask: pd.DataFrame,
                      train_meta: dict[str, object], test_meta: dict[str, object],
                      config: dict[str, object], run_mode: str, output_dir: Path,
                      imputer_name: str, seed: int, models: list[str] | None = None,
                      indicators: bool = False) -> None:
    scores_path = output_dir / f"{run_mode}_scores.csv"
    quality_path = output_dir / f"{run_mode}_imputation_quality.csv"
    models = models or MAIN_MODELS
    try:
        imputer = make_imputer(imputer_name, ds.numeric_features, seed=seed, config=config)
        t0 = time.perf_counter()
        imputer.fit(masked_train)
        fit_seconds = time.perf_counter() - t0
        t1 = time.perf_counter()
        imputed_train = imputer.transform(masked_train)
        imputed_test = imputer.transform(masked_test)
        transform_seconds = time.perf_counter() - t1
        if imputed_train.isna().any().any() or imputed_test.isna().any().any():
            raise ValueError("Imputer left unresolved missing cells")
        quality = _imputation_scores(truth_test, imputed_test, test_mask,
                                     ds.numeric_features, truth_train)
        qrow = _base_row(run_mode, ds, fold_id, train_meta.get("mechanism", ""),
                         float(train_meta["requested_rate"]), imputer_name, "")
        qrow.update(quality)
        qrow.update({"fit_seconds": fit_seconds, "transform_seconds": transform_seconds,
                     "train_synthetic_cells": train_meta["synthetic_masked_cells"],
                     "test_synthetic_cells": test_meta["synthetic_masked_cells"],
                     "test_realized_rate": test_meta["realized_rate_all_predictor_cells"],
                     "status": "ok"})
        _append_csv(quality_path, qrow)
        indicator_cols: list[str] = []
        if indicators:
            indicator_cols = [f"missing__{col}" for col in train_mask.columns]
            train_features = imputed_train.copy()
            test_features = imputed_test.copy()
            for col, ind in zip(train_mask.columns, indicator_cols):
                train_features[ind] = masked_train[col].isna().astype(float).to_numpy()
                test_features[ind] = masked_test[col].isna().astype(float).to_numpy()
            num_features = ds.numeric_features + indicator_cols
            cat_features = ds.categorical_features
        else:
            train_features, test_features = imputed_train, imputed_test
            num_features = ds.numeric_features
            cat_features = ds.categorical_features
        for model_name in models:
            score_imputer_name = f"{imputer_name}_indicators" if indicators else imputer_name
            if _already_done(scores_path, run_mode, (ds.name, fold_id,
                              train_meta.get("mechanism", ""), float(train_meta["requested_rate"]),
                              score_imputer_name, model_name)):
                continue
            try:
                prediction, probabilities, model_fit_s, predict_s = fit_predict(
                    model_name, train_features, y_train, test_features,
                    numeric_features=num_features, categorical_features=cat_features,
                    seed=seed, config=config,
                )
                row = _base_row(run_mode, ds, fold_id, train_meta.get("mechanism", ""),
                                float(train_meta["requested_rate"]), score_imputer_name, model_name)
                row.update(score_predictions(y_test, prediction, probabilities))
                row.update({"imputer_fit_seconds": fit_seconds,
                            "imputer_transform_seconds": transform_seconds,
                            "model_fit_seconds": model_fit_s, "prediction_seconds": predict_s,
                            "total_seconds": fit_seconds + transform_seconds + model_fit_s + predict_s,
                            "native_nan": False, "indicator_ablation": indicators,
                            "train_realized_rate": train_meta["realized_rate_all_predictor_cells"],
                            "test_realized_rate": test_meta["realized_rate_all_predictor_cells"],
                            "status": "ok"})
                _append_csv(scores_path, row)
            except Exception as exc:
                _append_error(output_dir, run_mode, ds.name, fold_id, score_imputer_name, model_name, exc)
    except Exception as exc:
        _append_error(output_dir, run_mode, ds.name, fold_id, imputer_name, "imputer_fit_or_transform", exc)


def run_main(root: Path, config: dict[str, object], *, pilot: bool,
             selected_datasets: list[str] | None = None, limit_blocks: int | None = None,
             run_tag: str | None = None) -> Path:
    run_mode = run_tag or ("pilot" if pilot else "full")
    output_dir = root / "missing_data_research" / "outputs" / "runs" / run_mode
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "tables").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=logs_dir / f"{run_mode}.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", force=True)
    datasets = load_all(root)
    if selected_datasets:
        datasets = {name: ds for name, ds in datasets.items() if name in selected_datasets}
    audit_path = output_dir / "tables" / "dataset_audit.csv"
    dataset_audit(datasets).to_csv(audit_path, index=False, encoding="utf-8")
    (logs_dir / f"{run_mode}_environment.json").write_text(json.dumps({
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": __import__("sklearn").__version__,
        "xgboost": __import__("xgboost").__version__,
        "seed": config["seed"], "mode": run_mode,
    }, indent=2), encoding="utf-8")

    if pilot:
        mechanisms = ["MCAR", "MNAR_logistic"]
        rates = [0.2]
    else:
        mechanisms = list(config["mechanisms"])
        rates = [float(v) for v in config["missing_rates"]]
    configured_imputers = list(config["imputers"])
    imputers = [name for name in configured_imputers if name not in EXCLUDED_METHODS]
    exclusion_path = output_dir / "tables" / "method_exclusions.csv"
    excluded = [{"method": name, "reason": reason} for name, reason in EXCLUDED_METHODS.items()
                if name in configured_imputers]
    if excluded:
        pd.DataFrame(excluded).to_csv(exclusion_path, index=False, encoding="utf-8")
    started = time.perf_counter()
    block_count = 0
    total_blocks = len(datasets) * len(mechanisms) * len(rates)
    for d_idx, ds in enumerate(datasets.values()):
        folds = _folds(ds, config, pilot)
        for fold_id, train_indices, test_indices in folds:
            truth_train = ds.X.iloc[train_indices].reset_index(drop=True)
            truth_test = ds.X.iloc[test_indices].reset_index(drop=True)
            y_train = ds.y.iloc[train_indices].reset_index(drop=True)
            y_test = ds.y.iloc[test_indices].reset_index(drop=True)
            base_seed = _seed(config, d_idx, fold_id)
            _run_baseline(ds, fold_id, truth_train, y_train, truth_test, y_test,
                          config, run_mode, output_dir, base_seed)
            for m_idx, mechanism in enumerate(mechanisms):
                for r_idx, rate in enumerate(rates):
                    if limit_blocks is not None and block_count >= limit_blocks:
                        break
                    print(f"[{run_mode}] {ds.name} | fold {fold_id} | {mechanism} | {rate:.0%}", flush=True)
                    logging.info("start %s fold=%s mechanism=%s rate=%s", ds.name, fold_id, mechanism, rate)
                    masked_train, masked_test, train_meta, test_meta = _mask_for_pair(
                        ds, truth_train, truth_test, mechanism, rate,
                        _seed(config, d_idx, fold_id, m_idx, r_idx),
                    )
                    train_meta["mechanism"] = mechanism
                    test_meta["mechanism"] = mechanism
                    train_mask = truth_train.notna() & masked_train.isna()
                    test_mask = truth_test.notna() & masked_test.isna()
                    _run_native_xgb(ds, fold_id, masked_train, y_train, masked_test, y_test,
                                    config, run_mode, output_dir,
                                    _seed(config, d_idx, fold_id, m_idx, r_idx, 800),
                                    mechanism, rate, train_meta, test_meta)
                    for i_idx, imputer_name in enumerate(imputers):
                        _evaluate_imputer(
                            ds, fold_id, truth_train, y_train, truth_test, y_test,
                            truth_train, truth_test, masked_train, masked_test,
                            train_mask, test_mask, train_meta, test_meta, config,
                            run_mode, output_dir, imputer_name,
                            _seed(config, d_idx, fold_id, m_idx, r_idx, i_idx),
                        )
                    block_count += 1
                    logging.info("done %s fold=%s mechanism=%s rate=%s", ds.name, fold_id, mechanism, rate)
                if limit_blocks is not None and block_count >= limit_blocks:
                    break
            if limit_blocks is not None and block_count >= limit_blocks:
                break
        if limit_blocks is not None and block_count >= limit_blocks:
            break

    elapsed = time.perf_counter() - started
    result_path = output_dir / "tables" / f"{run_mode}_run_summary.json"
    score_path = output_dir / f"{run_mode}_scores.csv"
    rows_written = len(pd.read_csv(score_path)) if score_path.exists() else 0
    summary = {"mode": run_mode, "blocks_completed_this_run": block_count,
               "elapsed_seconds": elapsed, "elapsed_minutes": elapsed / 60,
               "score_rows_in_file": rows_written, "datasets": list(datasets),
               "mechanisms": mechanisms, "rates": rates,
               "imputers": imputers, "excluded_methods": excluded, "models": MAIN_MODELS}
    if pilot:
        estimated_blocks = len(datasets) * len(_folds(next(iter(datasets.values())), config, False)) * \
            len(config["mechanisms"]) * len(config["missing_rates"])
        estimate = elapsed * estimated_blocks / max(block_count, 1)
        summary["rough_full_grid_minutes_estimate"] = estimate / 60
        (output_dir / "tables" / "runtime_estimate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    result_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output_dir
