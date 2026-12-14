from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def _stable_category_score(dataset: str, column: str, value: object) -> float:
    token = f"{dataset}|{column}|{value}".encode("utf-8", errors="replace")
    digest = hashlib.blake2b(token, digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(2**64 - 1)


def _stats(reference: pd.DataFrame, numeric_features: list[str]) -> dict[str, tuple[float, float]]:
    stats = {}
    for col in numeric_features:
        values = pd.to_numeric(reference[col], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values):
            median = float(np.median(values))
            scale = float(np.std(values)) or 1.0
            stats[col] = (median, scale)
    return stats


def make_mask(
    X: pd.DataFrame,
    *,
    rate: float,
    mechanism: str,
    seed: int,
    dataset_name: str,
    numeric_features: list[str],
    reference: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Make an exact-size synthetic mask over predictor cells.

    Existing NaNs are ineligible and are not counted as synthetic removals. MAR
    reserves one observed driver feature. For MNAR, feature-value risk weights
    are sampled without replacement and calibrated to the requested cell count.
    """
    if not 0 < rate < 1:
        raise ValueError("rate must be between 0 and 1")
    if mechanism not in {"MCAR", "MAR", "MNAR_threshold", "MNAR_logistic"}:
        raise ValueError(f"Unknown mechanism: {mechanism}")
    reference = X if reference is None else reference
    n_rows, n_cols = X.shape
    mask = np.zeros((n_rows, n_cols), dtype=bool)
    eligible = X.notna().to_numpy()

    driver = None
    if mechanism == "MAR":
        driver = "age" if "age" in X.columns else (numeric_features[0] if numeric_features else X.columns[0])
        driver_idx = X.columns.get_loc(driver)
        eligible[:, driver_idx] = False

    target_count = int(round(rate * n_rows * n_cols))
    candidates = np.argwhere(eligible)
    if target_count > len(candidates):
        raise ValueError(
            f"Cannot reach {rate:.0%} synthetic missingness: {target_count} requested, "
            f"{len(candidates)} eligible cells"
        )
    rng = np.random.default_rng(seed)
    weights = np.ones(len(candidates), dtype=float)

    if mechanism == "MAR":
        values = pd.to_numeric(X[driver], errors="coerce").to_numpy(dtype=float)
        ref_values = pd.to_numeric(reference[driver], errors="coerce").to_numpy(dtype=float)
        center = float(np.nanmedian(ref_values))
        scale = float(np.nanstd(ref_values)) or 1.0
        row_risk = np.clip((values - center) / scale, -3.0, 3.0)
        weights = np.exp(0.9 * row_risk[candidates[:, 0]])
    elif mechanism.startswith("MNAR"):
        ref_stats = _stats(reference, numeric_features)
        feature_order = {col: idx for idx, col in enumerate(X.columns)}
        for col_idx, col in enumerate(X.columns):
            cell_ids = np.flatnonzero(candidates[:, 1] == col_idx)
            if not len(cell_ids):
                continue
            row_ids = candidates[cell_ids, 0]
            values = X.iloc[row_ids, col_idx]
            direction = 1.0 if feature_order[col] % 2 == 0 else -1.0
            if col in numeric_features:
                center, scale = ref_stats.get(col, (0.0, 1.0))
                numeric_values = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
                z = (numeric_values - center) / scale
                if mechanism == "MNAR_threshold":
                    ref_values = pd.to_numeric(reference[col], errors="coerce").dropna().to_numpy(dtype=float)
                    if len(ref_values):
                        q = 0.8 if direction > 0 else 0.2
                        cutoff = float(np.quantile(ref_values, q))
                        is_extreme = numeric_values >= cutoff if direction > 0 else numeric_values <= cutoff
                        weights[cell_ids] = np.where(is_extreme, 16.0, 1.0)
                else:
                    weights[cell_ids] = 1.0 + 12.0 / (1.0 + np.exp(-np.clip(direction * z, -15, 15)))
            else:
                score_cache: dict[str, float] = {}
                scores = []
                for value in values:
                    key = str(value)
                    if key not in score_cache:
                        score_cache[key] = _stable_category_score(dataset_name, col, value)
                    scores.append(score_cache[key])
                risk = np.asarray(scores) if direction > 0 else 1.0 - np.asarray(scores)
                if mechanism == "MNAR_threshold":
                    weights[cell_ids] = np.where(risk >= 0.8, 16.0, 1.0)
                else:
                    weights[cell_ids] = 1.0 + 12.0 / (1.0 + np.exp(-np.clip(8.0 * (risk - 0.5), -15, 15)))

    probabilities = weights / weights.sum()
    selected = rng.choice(len(candidates), size=target_count, replace=False, p=probabilities)
    chosen = candidates[selected]
    mask[chosen[:, 0], chosen[:, 1]] = True
    mask_frame = pd.DataFrame(mask, columns=X.columns, index=X.index)
    masked = X.mask(mask_frame)
    metadata = {
        "requested_rate": float(rate),
        "synthetic_masked_cells": int(mask.sum()),
        "all_predictor_cells": int(n_rows * n_cols),
        "realized_rate_all_predictor_cells": float(mask.sum() / (n_rows * n_cols)),
        "preexisting_missing_cells": int(X.isna().sum().sum()),
        "mar_driver": driver,
    }
    return masked, {"mask": mask_frame, **metadata}
