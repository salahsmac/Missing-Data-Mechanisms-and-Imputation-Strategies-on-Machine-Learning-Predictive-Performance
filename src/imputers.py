from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import BayesianRidge


def _mode(series: pd.Series) -> object:
    values = series.dropna()
    if values.empty:
        return "__MISSING__"
    modes = values.mode(dropna=True)
    return modes.iloc[0] if len(modes) else values.iloc[0]


class SimpleMixedImputer:
    def __init__(self, numeric_features: list[str], strategy: str):
        self.numeric_features = list(numeric_features)
        self.strategy = strategy
        self.fill_values: dict[str, object] = {}

    def fit(self, X: pd.DataFrame) -> "SimpleMixedImputer":
        for col in X.columns:
            values = X[col].dropna()
            if col in self.numeric_features:
                self.fill_values[col] = float(values.median() if self.strategy == "median" else values.mean()) if len(values) else 0.0
            else:
                self.fill_values[col] = _mode(X[col])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col, value in self.fill_values.items():
            out[col] = out[col].fillna(value)
        return out


class MixedKNNImputer:
    """Gower-style KNN for mixed numeric and nominal columns.

    For large training folds, candidate reference rows are sampled with a fixed
    seed for tractable and reproducible distance calculations.
    """

    def __init__(self, numeric_features: list[str], n_neighbors: int = 5,
                 max_reference: int = 384, seed: int = 0):
        self.numeric_features = set(numeric_features)
        self.n_neighbors = n_neighbors
        self.max_reference = max_reference
        self.seed = seed
        self.reference: pd.DataFrame | None = None
        self.scales: dict[str, float] = {}
        self.fill: dict[str, object] = {}

    def fit(self, X: pd.DataFrame) -> "MixedKNNImputer":
        rng = np.random.default_rng(self.seed)
        ids = np.arange(len(X))
        if len(ids) > self.max_reference:
            ids = np.sort(rng.choice(ids, size=self.max_reference, replace=False))
        self.reference = X.iloc[ids].reset_index(drop=True).copy()
        for col in X.columns:
            observed = X[col].dropna()
            if col in self.numeric_features:
                q25, q75 = observed.quantile([0.25, 0.75]) if len(observed) else (0.0, 1.0)
                self.scales[col] = float(q75 - q25) or float(observed.std() if len(observed) else 1.0) or 1.0
                self.fill[col] = float(observed.median()) if len(observed) else 0.0
            else:
                self.fill[col] = _mode(X[col])
        return self

    def _distances(self, query: pd.Series, target_col: str) -> np.ndarray:
        assert self.reference is not None
        ref = self.reference
        total = np.zeros(len(ref), dtype=float)
        count = np.zeros(len(ref), dtype=float)
        for col in ref.columns:
            if col == target_col or pd.isna(query[col]):
                continue
            ref_values = ref[col]
            valid = ref_values.notna().to_numpy()
            count += valid
            if col in self.numeric_features:
                delta = np.abs(pd.to_numeric(ref_values, errors="coerce").to_numpy(dtype=float) - float(query[col]))
                distance = np.clip(delta / self.scales[col], 0.0, 1.0)
            else:
                distance = (ref_values.astype(object).to_numpy() != query[col]).astype(float)
            total += np.where(valid, distance, 0.0)
        return np.divide(total, count, out=np.full_like(total, np.inf), where=count > 0)

    def _distance_batch(self, queries: pd.DataFrame, ref: pd.DataFrame, target_col: str) -> np.ndarray:
        total = np.zeros((len(queries), len(ref)), dtype=np.float32)
        count = np.zeros((len(queries), len(ref)), dtype=np.float32)
        for col in ref.columns:
            if col == target_col:
                continue
            q_values = queries[col].to_numpy()
            r_values = ref[col].to_numpy()
            q_valid = pd.notna(q_values)
            r_valid = pd.notna(r_values)
            common = q_valid[:, None] & r_valid[None, :]
            if col in self.numeric_features:
                q_num = pd.to_numeric(pd.Series(q_values), errors="coerce").to_numpy(dtype=float)
                r_num = pd.to_numeric(pd.Series(r_values), errors="coerce").to_numpy(dtype=float)
                delta = np.minimum(np.abs(q_num[:, None] - r_num[None, :]) / self.scales[col], 1.0)
            else:
                delta = (q_values[:, None] != r_values[None, :]).astype(np.float32)
            total += np.where(common, delta, 0.0)
            count += common
        return np.divide(total, count, out=np.full_like(total, np.inf), where=count > 0)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.reference is None:
            raise RuntimeError("fit must be called before transform")
        out = X.copy()
        for col in X.columns:
            missing_rows = np.flatnonzero(X[col].isna().to_numpy())
            if not len(missing_rows):
                continue
            ref = self.reference
            eligible_ref = ref[col].notna().to_numpy()
            if not eligible_ref.any():
                out[col] = out[col].fillna(self.fill[col])
                continue
            ref_rows = ref.loc[eligible_ref].reset_index(drop=True)
            target_values = ref_rows[col].to_numpy()
            query_block_size = 256
            for start in range(0, len(missing_rows), query_block_size):
                row_ids = missing_rows[start:start + query_block_size]
                queries = X.iloc[row_ids]
                distances = self._distance_batch(queries, ref_rows, col)
                for local_idx, row_idx in enumerate(row_ids):
                    finite = np.flatnonzero(np.isfinite(distances[local_idx]))
                    if not len(finite):
                        value = self.fill[col]
                    else:
                        nearest = finite[np.argsort(distances[local_idx, finite])[:self.n_neighbors]]
                        neighbor_values = target_values[nearest]
                        if col in self.numeric_features:
                            value = float(np.mean(neighbor_values.astype(float)))
                        else:
                            value = _mode(pd.Series(neighbor_values))
                    out.iat[row_idx, out.columns.get_loc(col)] = value
        return out


def _encode_frame(X: pd.DataFrame, numeric_features: list[str],
                  category_maps: dict[str, dict[object, int]], fill_values: dict[str, object]) -> np.ndarray:
    matrix = np.empty((len(X), X.shape[1]), dtype=float)
    for j, col in enumerate(X.columns):
        if col in numeric_features:
            matrix[:, j] = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float)
        else:
            mapping = category_maps[col]
            mode_code = mapping.get(fill_values[col], 0)
            matrix[:, j] = [mapping.get(value, mode_code) if pd.notna(value) else np.nan for value in X[col]]
    return matrix


@dataclass
class _Step:
    column_index: int
    model: Any
    observed_features: list[int]
    is_numeric: bool
    residuals: np.ndarray | None = None
    random_state: int = 0


class ChainedMixedImputer:
    """Mixed-type chained equations with tree or Bayesian conditional models."""

    def __init__(self, numeric_features: list[str], *, model: str = "linear",
                 max_iter: int = 3, n_estimators: int = 30, seed: int = 0,
                 stochastic: bool = False):
        self.numeric_features = set(numeric_features)
        self.model_kind = model
        self.max_iter = max_iter
        self.n_estimators = n_estimators
        self.seed = seed
        self.stochastic = stochastic
        self.columns: list[str] = []
        self.category_maps: dict[str, dict[object, int]] = {}
        self.fill_values: dict[str, object] = {}
        self.steps_by_iteration: list[list[_Step]] = []

    def _initial(self, X: pd.DataFrame) -> np.ndarray:
        matrix = _encode_frame(X, list(self.numeric_features), self.category_maps, self.fill_values)
        for j, col in enumerate(self.columns):
            missing = ~np.isfinite(matrix[:, j])
            if col in self.numeric_features:
                matrix[missing, j] = float(self.fill_values[col])
            else:
                matrix[missing, j] = self.category_maps[col].get(self.fill_values[col], 0)
        return matrix

    def _make_model(self, col: str, iteration: int):
        seed = self.seed + 101 * iteration + self.columns.index(col)
        if self.model_kind == "forest":
            if col in self.numeric_features:
                return ExtraTreesRegressor(n_estimators=self.n_estimators, min_samples_leaf=2,
                                           max_features=1.0, n_jobs=1, random_state=seed)
            return ExtraTreesClassifier(n_estimators=self.n_estimators, min_samples_leaf=2,
                                        max_features=1.0, n_jobs=1, random_state=seed)
        if col in self.numeric_features:
            return BayesianRidge()
        return ExtraTreesClassifier(n_estimators=max(10, self.n_estimators // 2), min_samples_leaf=2,
                                    max_features=1.0, n_jobs=1, random_state=seed)

    def fit(self, X: pd.DataFrame) -> "ChainedMixedImputer":
        self.columns = list(X.columns)
        for col in self.columns:
            observed = X[col].dropna()
            if col in self.numeric_features:
                self.fill_values[col] = float(observed.median()) if len(observed) else 0.0
            else:
                self.fill_values[col] = _mode(X[col])
                values = list(pd.unique(observed))
                self.category_maps[col] = {value: i for i, value in enumerate(values)}
        current = self._initial(X)
        original = X.reset_index(drop=True)
        for iteration in range(self.max_iter):
            iteration_steps: list[_Step] = []
            for j, col in enumerate(self.columns):
                miss = original[col].isna().to_numpy()
                if not miss.any() or miss.all():
                    continue
                obs = ~miss
                feature_ids = [idx for idx in range(len(self.columns)) if idx != j]
                model = self._make_model(col, iteration)
                target = current[obs, j]
                model.fit(current[np.ix_(obs, feature_ids)], target)
                random_state = self.seed + iteration * 1009 + j
                prediction = np.asarray(model.predict(current[np.ix_(miss, feature_ids)]), dtype=float)
                residuals = None
                if col not in self.numeric_features:
                    if self.stochastic and hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(current[np.ix_(miss, feature_ids)])
                        rng = np.random.default_rng(random_state)
                        prediction = np.asarray([
                            rng.choice(model.classes_, p=row / row.sum()) for row in probabilities
                        ], dtype=float)
                    else:
                        prediction = np.clip(np.rint(prediction), 0, max(0, len(self.category_maps[col]) - 1))
                elif self.stochastic:
                    residuals = target - np.asarray(model.predict(current[np.ix_(obs, feature_ids)]), dtype=float)
                    residuals = residuals[np.isfinite(residuals)]
                    if len(residuals):
                        rng = np.random.default_rng(random_state)
                        prediction = prediction + rng.choice(residuals, size=len(prediction), replace=True)
                current[miss, j] = prediction
                iteration_steps.append(_Step(j, model, feature_ids, col in self.numeric_features,
                                             residuals=residuals, random_state=random_state))
            self.steps_by_iteration.append(iteration_steps)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        matrix = self._initial(X)
        original = X.reset_index(drop=True)
        for iteration_steps in self.steps_by_iteration:
            for step in iteration_steps:
                col = self.columns[step.column_index]
                miss = original[col].isna().to_numpy()
                if not miss.any():
                    continue
                prediction = np.asarray(step.model.predict(matrix[np.ix_(miss, step.observed_features)]), dtype=float)
                if not step.is_numeric:
                    if self.stochastic and hasattr(step.model, "predict_proba"):
                        probabilities = step.model.predict_proba(matrix[np.ix_(miss, step.observed_features)])
                        rng = np.random.default_rng(step.random_state + len(X))
                        prediction = np.asarray([
                            rng.choice(step.model.classes_, p=row / row.sum()) for row in probabilities
                        ], dtype=float)
                    else:
                        prediction = np.clip(np.rint(prediction), 0, max(0, len(self.category_maps[col]) - 1))
                elif self.stochastic and step.residuals is not None and len(step.residuals):
                    rng = np.random.default_rng(step.random_state + len(X))
                    prediction = prediction + rng.choice(step.residuals, size=len(prediction), replace=True)
                matrix[miss, step.column_index] = prediction
        data = {}
        for j, col in enumerate(self.columns):
            values = matrix[:, j]
            if col in self.numeric_features:
                data[col] = values.astype(float)
            else:
                inverse = {code: value for value, code in self.category_maps[col].items()}
                data[col] = [inverse.get(int(round(value)), self.fill_values[col]) for value in values]
        return pd.DataFrame(data, index=X.index)


class HyperImputeMixed:
    """Adapter to HyperImpute's plugin API; fit/transform compatibility is checked at run time."""

    def __init__(self, seed: int = 0):
        raise RuntimeError(
            "Excluded for leakage safety: the current HyperImputePlugin._transform() "
            "calls its internal fit_transform() on the matrix passed to transform()."
        )

    def fit(self, X: pd.DataFrame) -> "HyperImputeMixed":
        self.columns = list(X.columns)
        if not hasattr(self.plugin, "fit") or not hasattr(self.plugin, "transform"):
            raise RuntimeError("Installed HyperImpute plugin has no separate fit/transform API; refusing test-fold fitting")
        self.plugin.fit(X.copy())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        transformed = self.plugin.transform(X.copy())
        return pd.DataFrame(transformed, columns=self.columns, index=X.index)


def make_imputer(name: str, numeric_features: list[str], *, seed: int,
                 config: dict[str, object]):
    if name == "mean_mode":
        return SimpleMixedImputer(numeric_features, "mean")
    if name == "median_mode":
        return SimpleMixedImputer(numeric_features, "median")
    if name == "mixed_knn":
        return MixedKNNImputer(numeric_features, n_neighbors=int(config.get("knn_neighbors", 5)),
                               max_reference=int(config.get("knn_reference_rows", 384)), seed=seed)
    if name == "iterative":
        return ChainedMixedImputer(numeric_features, model="linear",
                                   max_iter=int(config.get("iterative_max_iter", 3)),
                                   n_estimators=int(config.get("iterative_trees", 30)), seed=seed)
    if name == "missforest":
        return ChainedMixedImputer(numeric_features, model="forest",
                                   max_iter=int(config.get("missforest_max_iter", 2)),
                                   n_estimators=int(config.get("missforest_trees", 20)), seed=seed)
    if name == "hyperimpute":
        return HyperImputeMixed(seed=seed)
    if name == "mice_multiple":
        return ChainedMixedImputer(numeric_features, model="forest",
                                   max_iter=int(config.get("iterative_max_iter", 3)),
                                   n_estimators=int(config.get("mice_trees", 20)), seed=seed,
                                   stochastic=True)
    raise ValueError(f"Unknown imputer: {name}")
