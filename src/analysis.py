from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _summary(frame: pd.DataFrame, group_columns: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(group_columns, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_columns, keys))
        row = {**base, "n_folds": int(group[metrics[0]].count()) if metrics else len(group)}
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            n = len(values)
            mean = float(values.mean()) if n else np.nan
            se = float(values.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if n > 1 else np.nan
            row[f"{metric}_ci95_low"] = mean - 1.96 * se if n > 1 else np.nan
            row[f"{metric}_ci95_high"] = mean + 1.96 * se if n > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _save_figure(fig: plt.Figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def analyze(output_dir: Path, run_mode: str = "full") -> None:
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    score_path = output_dir / f"{run_mode}_scores.csv"
    if not score_path.exists():
        return
    scores = pd.read_csv(score_path)
    scores = scores[scores["status"].eq("ok")].copy()
    if scores.empty:
        return
    score_metrics = [m for m in ["macro_f1", "balanced_accuracy", "roc_auc_ovr"] if m in scores]
    summary = _summary(scores, ["dataset", "mechanism", "rate", "imputer", "model"], score_metrics)
    summary.to_csv(table_dir / f"{run_mode}_summary_by_condition.csv", index=False)

    quality_path = output_dir / f"{run_mode}_imputation_quality.csv"
    quality = pd.read_csv(quality_path) if quality_path.exists() else pd.DataFrame()
    if not quality.empty:
        quality = quality[quality["status"].eq("ok")].copy()
        # The imputation is repeated for each prediction model, but reconstruction
        # metrics refer to the same masked cells. Keep one metric record per unique
        # dataset/fold/mask/imputer condition; runtime remains in the score table.
        quality = quality.drop_duplicates(
            ["dataset", "fold", "mechanism", "rate", "imputer"], keep="first")
        qmetrics = [m for m in ["numeric_mae", "numeric_rmse", "numeric_nrmse", "categorical_accuracy"] if m in quality]
        qsummary = _summary(quality, ["dataset", "mechanism", "rate", "imputer"], qmetrics)
        qsummary.to_csv(table_dir / f"{run_mode}_imputation_summary.csv", index=False)

    runtime_cols = [c for c in ["imputer_fit_seconds", "imputer_transform_seconds", "model_fit_seconds", "prediction_seconds", "total_seconds"] if c in scores]
    runtime = scores.groupby(["dataset", "imputer", "model"], dropna=False)[runtime_cols].agg(["mean", "median", "std"]).reset_index()
    runtime.columns = ["_".join(str(c) for c in col if c).strip("_") if isinstance(col, tuple) else col for col in runtime.columns]
    runtime.to_csv(table_dir / f"{run_mode}_runtime_summary.csv", index=False)

    # Paired fold-level score differences are retained for later corrected tests.
    pair_keys = ["dataset", "fold", "mechanism", "rate", "model"]
    native_rows = scores[scores["imputer"].eq("native_nan") & scores["rate"].gt(0)]
    if not native_rows.empty:
        native_models = native_rows["model"].dropna().unique()
        candidates = scores[
            scores["rate"].gt(0)
            & scores["model"].isin(native_models)
            & ~scores["imputer"].isin(["native_nan", "complete_reference"])
        ]
        native_differences = candidates.merge(
            native_rows[pair_keys + ["macro_f1"]], on=pair_keys,
            suffixes=("", "_native"), validate="many_to_one")
        native_differences["macro_f1_difference"] = (
            native_differences["macro_f1"] - native_differences["macro_f1_native"])
        native_differences = native_differences.rename(columns={"imputer": "strategy"})
        native_differences[[*pair_keys, "strategy", "macro_f1_difference"]].to_csv(
            table_dir / f"{run_mode}_paired_vs_native_nan.csv", index=False)
        _summary(native_differences,
                 ["dataset", "mechanism", "rate", "model", "strategy"],
                 ["macro_f1_difference"]).to_csv(
            table_dir / f"{run_mode}_paired_vs_native_nan_summary.csv", index=False)
    reference = scores[scores["imputer"] == "complete_reference"][["dataset", "fold", "model", "macro_f1"]]
    conditional = scores[scores["rate"].gt(0) & scores["imputer"].ne("native_nan")].merge(
        reference, on=["dataset", "fold", "model"], suffixes=("", "_complete"))
    if not conditional.empty:
        conditional["macro_f1_difference_vs_complete"] = conditional["macro_f1"] - conditional["macro_f1_complete"]
        conditional = conditional.rename(columns={"imputer": "strategy"})
        conditional[["dataset", "fold", "mechanism", "rate", "strategy", "model",
                     "macro_f1", "macro_f1_complete", "macro_f1_difference_vs_complete"]].to_csv(
            table_dir / f"{run_mode}_paired_vs_complete_reference.csv", index=False)
        _summary(conditional,
                 ["dataset", "mechanism", "rate", "model", "strategy"],
                 ["macro_f1_difference_vs_complete"]).to_csv(
            table_dir / f"{run_mode}_paired_vs_complete_reference_summary.csv", index=False)

    datasets = list(scores["dataset"].dropna().unique())
    mechanisms = [m for m in ["MCAR", "MAR", "MNAR_threshold", "MNAR_logistic"] if m in scores["mechanism"].unique()]
    methods = [m for m in scores["imputer"].unique() if m not in {"complete_reference", "native_nan"}]
    palette = plt.get_cmap("tab10")
    color = {method: palette(i % 10) for i, method in enumerate(methods)}

    # One grid per predictive model: rows are datasets and columns are mechanisms.
    for model in ["logistic_regression", "random_forest", "xgboost"]:
        view = scores[(scores["model"] == model) & scores["rate"].gt(0)]
        if view.empty:
            continue
        fig, axes = plt.subplots(max(1, len(datasets)), max(1, len(mechanisms)),
                                 figsize=(4.2 * max(1, len(mechanisms)), 3.0 * max(1, len(datasets))),
                                 squeeze=False, sharex=True)
        for i, dataset in enumerate(datasets):
            for j, mechanism in enumerate(mechanisms):
                ax = axes[i, j]
                subset = view[(view["dataset"] == dataset) & (view["mechanism"] == mechanism)]
                for method in methods:
                    curve = subset[subset["imputer"] == method].groupby("rate")["macro_f1"].agg(["mean", "sem"]).reset_index()
                    if curve.empty:
                        continue
                    ax.plot(curve["rate"] * 100, curve["mean"], marker="o", linewidth=1.6,
                            label=method, color=color[method])
                    if curve["sem"].notna().any():
                        ax.fill_between(curve["rate"] * 100, curve["mean"] - 1.96 * curve["sem"],
                                         curve["mean"] + 1.96 * curve["sem"], alpha=0.12, color=color[method])
                baseline = scores[(scores["dataset"] == dataset) &
                                  (scores["imputer"] == "complete_reference") & (scores["model"] == model)]
                if not baseline.empty:
                    ax.axhline(baseline["macro_f1"].mean(), color="black", linestyle="--", linewidth=1,
                               label="complete reference" if i == 0 and j == 0 else None)
                ax.set_title(f"{dataset} | {mechanism}", fontsize=9)
                ax.set_xlabel("Predictor cells hidden (%)")
                ax.set_ylabel("Macro-F1")
                ax.grid(alpha=0.25)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=min(6, len(labels)),
                   bbox_to_anchor=(0.5, 1.02), fontsize=8)
        fig.suptitle(f"Macro-F1 across missingness conditions — {model.replace('_', ' ').title()}", y=1.06)
        _save_figure(fig, figure_dir, f"{run_mode}_macro_f1_{model}")

    if not quality.empty:
        numeric = quality[quality["rate"].gt(0)]
        if "numeric_nrmse" in numeric:
            fig, axes = plt.subplots(1, max(1, len(datasets)), figsize=(5.0 * max(1, len(datasets)), 4.0), squeeze=False)
            for i, dataset in enumerate(datasets):
                ax = axes[0, i]
                subset = numeric[numeric["dataset"] == dataset]
                for method in methods:
                    for mechanism in mechanisms:
                        curve = subset[(subset["imputer"] == method) & (subset["mechanism"] == mechanism)].groupby("rate")["numeric_nrmse"].mean()
                        if not curve.empty:
                            ax.plot(curve.index * 100, curve.values, marker="o", linewidth=1.2,
                                    color=color[method], linestyle={"MCAR": "-", "MAR": "--", "MNAR_threshold": ":", "MNAR_logistic": "-."}.get(mechanism, "-"),
                                    label=f"{method} / {mechanism}" if i == 0 else None)
                ax.set_title(dataset)
                ax.set_xlabel("Predictor cells hidden (%)")
                ax.set_ylabel("Mean feature-scaled RMSE")
                ax.grid(alpha=0.25)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            if labels:
                fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=4, fontsize=7)
            fig.suptitle("Reconstruction quality on deliberately hidden numeric cells", y=1.12)
            _save_figure(fig, figure_dir, f"{run_mode}_numeric_imputation_quality")

        if "categorical_accuracy" in numeric and numeric["categorical_accuracy"].notna().any():
            fig, ax = plt.subplots(figsize=(8, 5))
            subset = numeric[numeric["categorical_accuracy"].notna()]
            for method in methods:
                for mechanism in mechanisms:
                    curve = subset[(subset["imputer"] == method) & (subset["mechanism"] == mechanism)].groupby("rate")["categorical_accuracy"].mean()
                    if not curve.empty:
                        ax.plot(curve.index * 100, curve.values, marker="o", color=color[method],
                                linestyle={"MCAR": "-", "MAR": "--", "MNAR_threshold": ":", "MNAR_logistic": "-."}.get(mechanism, "-"),
                                label=f"{method} / {mechanism}")
            ax.set_title("Adult categorical-value reconstruction")
            ax.set_xlabel("Predictor cells hidden (%)")
            ax.set_ylabel("Exact category accuracy")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7, ncol=2)
            _save_figure(fig, figure_dir, f"{run_mode}_adult_categorical_recovery")

    runtime_plot = scores[scores["rate"].gt(0)].groupby("imputer")["total_seconds"].median().sort_values()
    if not runtime_plot.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        runtime_plot.plot.bar(ax=ax, color=[color.get(method, "gray") for method in runtime_plot.index])
        ax.set_ylabel("Median total pipeline seconds per fold")
        ax.set_xlabel("Handling strategy")
        ax.set_title("Runtime by imputation / missing-value strategy")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.25)
        _save_figure(fig, figure_dir, f"{run_mode}_runtime_by_strategy")


def analyze_ablations(output_dir: Path) -> None:
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    indicator_path = output_dir / "indicator_ablation.csv"
    if indicator_path.exists():
        frame = pd.read_csv(indicator_path)
        frame = frame.drop_duplicates(
            ["dataset", "fold", "mechanism", "rate", "imputer", "model", "indicators"], keep="last")
        frame.to_csv(indicator_path, index=False)
        summary = _summary(frame, ["dataset", "mechanism", "imputer", "model", "indicators"],
                           ["macro_f1", "balanced_accuracy", "roc_auc_ovr", "categorical_accuracy", "numeric_nrmse"])
        summary.to_csv(table_dir / "indicator_ablation_summary.csv", index=False)
        paired = frame.pivot_table(index=["dataset", "fold", "mechanism", "imputer", "model"],
                                   columns="indicators", values="macro_f1", aggfunc="first")
        if False in paired and True in paired:
            (paired[True] - paired[False]).rename("macro_f1_gain_with_indicators").reset_index().to_csv(
                table_dir / "indicator_ablation_paired_differences.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, model in zip(axes, ["logistic_regression", "random_forest"]):
            subset = summary[summary["model"] == model]
            labels = []
            without = []
            with_ind = []
            for (dataset, mechanism, imputer), group in subset.groupby(["dataset", "mechanism", "imputer"]):
                labels.append(f"{dataset}\n{mechanism}\n{imputer}")
                without.append(group.loc[~group["indicators"].astype(bool), "macro_f1_mean"].mean())
                with_ind.append(group.loc[group["indicators"].astype(bool), "macro_f1_mean"].mean())
            x = np.arange(len(labels))
            width = 0.36
            ax.bar(x - width / 2, without, width, label="without indicators")
            ax.bar(x + width / 2, with_ind, width, label="with indicators")
            ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=7)
            ax.set_title(model.replace("_", " ").title())
            ax.set_ylabel("Macro-F1")
            ax.grid(axis="y", alpha=0.25)
        axes[0].legend(fontsize=8)
        fig.suptitle("Missingness-indicator ablation (30% masked)")
        _save_figure(fig, figure_dir, "indicator_ablation_macro_f1")

    mice_path = output_dir / "mice_ablation.csv"
    if mice_path.exists():
        mice = pd.read_csv(mice_path)
        mice = mice.drop_duplicates(["dataset", "fold", "mechanism", "rate", "imputer", "model"], keep="last")
        mice.to_csv(mice_path, index=False)
        summary = _summary(mice, ["dataset", "mechanism", "model", "imputations"],
                           ["macro_f1", "balanced_accuracy", "roc_auc_ovr"])
        summary.to_csv(table_dir / "mice_ablation_summary.csv", index=False)
        if not mice.empty:
            fig, ax = plt.subplots(figsize=(7, 4))
            plot_data = mice.groupby(["dataset", "mechanism", "model"], as_index=False)["macro_f1"].mean()
            labels = [f"{d}\n{m}\n{model}" for d, m, model in zip(plot_data["dataset"], plot_data["mechanism"], plot_data["model"])]
            ax.bar(np.arange(len(plot_data)), plot_data["macro_f1"], color=plt.get_cmap("tab10")(np.arange(len(plot_data)) % 10))
            ax.set_xticks(np.arange(len(plot_data)), labels, rotation=45, ha="right", fontsize=7)
            ax.set_ylabel("Macro-F1")
            ax.set_title("MICE multiple-completion probability averaging")
            ax.grid(axis="y", alpha=0.25)
            _save_figure(fig, figure_dir, "mice_multiple_imputation_macro_f1")

    mice_quality_path = output_dir / "mice_ablation_quality.csv"
    if mice_quality_path.exists():
        quality = pd.read_csv(mice_quality_path)
        if not quality.empty:
            quality = quality.drop_duplicates(
                ["dataset", "fold", "mechanism", "rate", "imputer", "imputations"], keep="last")
            quality.to_csv(mice_quality_path, index=False)
            qsummary = _summary(quality, ["dataset", "mechanism", "imputer", "imputations"],
                                [c for c in ["numeric_mae", "numeric_rmse", "numeric_nrmse", "categorical_accuracy"] if c in quality])
            qsummary.to_csv(table_dir / "mice_ablation_quality_summary.csv", index=False)
