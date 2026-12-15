# Missing-Data Mechanisms and Imputation Strategies on Machine Learning Predictive Performance

This repository contains the code, research report, and academic presentation for a controlled comparison of missing-data mechanisms and imputation strategies. The project asks how masking patterns and missingness rates affect classification performance, value reconstruction, and runtime.

Read [REPORT.md](REPORT.md) for the research plan and [RESULTS_REPORT.md](RESULTS_REPORT.md) for the completed full-run analysis. [PROTOCOL.md](PROTOCOL.md) specifies the methods and evaluation rules. The 18-slide [full-results presentation](Research_Presentation_Full_Run_Results.pptx) summarizes the completed run for an academic review. The earlier [research-plan presentation](Research_Presentation_Missing_Data_Study.pptx) remains available.

## Research question

How do missingness mechanisms and rates affect predictive performance, reconstruction accuracy, and computational cost across imputation strategies and native missing-value handling?

## Project layout

- `run_experiment.py`: command-line entry point (`--pilot` or `--full`).
- `src/`: loading, mask generation, imputers, models, experiment runner, and analysis.
- `config.json`: fixed experiment settings and seeds.
- `outputs/runs/pilot/` and `outputs/runs/full/`: raw scores, tables, figures, logs, and environment manifests for the main grid.
- `outputs/ablations/`: missingness-indicator and MICE tables and figures.
- `requirements.txt`: pinned Python dependencies.
- `create_presentation.py`: creates the editable PowerPoint presentation.
- `Research_Presentation_Missing_Data_Study.pptx`: academic slide deck; regenerate with `python create_presentation.py`.
- `RESULTS_REPORT.md`: completed full-run results and interpretation.
- `create_results_presentation.py`: regenerates the results figures and presentation from the local `outputs/` files.
- `Research_Presentation_Full_Run_Results.pptx`: teacher-facing deck with completed findings.
- `report_figures/`: concise PNG/PDF figures used in the report and deck.
- `Research_Presentation_Simple_English.pptx`: simpler-language version of the results presentation.
- `PRESENTATION_SCRIPT_SIMPLE_ENGLISH.docx` and `.md`: slide-by-slide speaking script in simple English.
- `create_simple_english_materials.py`: regenerates the simpler deck and speaking script.

## Run

### Install

Python 3.14 is used for the current environment. From this directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Place the datasets

The source datasets are not copied into this repository. Place their folders beside the cloned `missing_data_research` folder, using these names:

- `adult`
- `breast+cancer+wisconsin+diagnostic`
- `dry+bean+dataset`
- `wine+quality`

The files and expected formats are listed in `src/data_loading.py`.

### Execute

From this directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe run_experiment.py --pilot
.\.venv\Scripts\python.exe run_experiment.py --pilot --run-tag pilot_grouped
.\.venv\Scripts\python.exe run_experiment.py --full
.\.venv\Scripts\python.exe run_experiment.py --ablations-only
```

The pilot uses one grouped split and fewer conditions to check the pipeline and estimate runtime. The full run uses `config.json` and then runs focused indicator and multiple-imputation ablations on Breast Cancer Wisconsin and Adult. Score rows are checkpointed as they complete. Use `--ablations-only` to run only the ablation phase.

## Protocol notes

- The outcome is never masked or used to generate a missingness mask.
- Synthetic missingness masks are generated once per dataset, fold, mechanism, and rate, then shared by every method.
- Repeated stratified grouped 5-fold CV (2 repeats) is used. Identical predictor rows are kept in the same fold, which prevents duplicate Adult records and repeated wine rows from crossing train/test.
- Imputers and all preprocessing are fit on training data only. Test masks are generated from held-out predictor values solely to simulate and score deliberate masking.
- Adult's source `?` values remain naturally missing and are passed to every method. They are ineligible for additional synthetic masking and excluded from reconstruction scores; requested synthetic rates still use all predictor cells as their denominator. The target is normalized to `<=50K` and `>50K`.
- Synthetic rates refer to the fraction of predictor cells deliberately hidden. For MAR, the driver column remains observed; the number of hidden cells is still calibrated to the same overall predictor-cell rate.
- Mixed-type KNN uses a Gower-style distance and a seeded 384-row reference sample from the training fold to keep Adult tractable.
- Adult categorical MNAR risk is assigned to category values using a stable, outcome-independent hash score. Numeric MNAR risk depends on within-fold numeric values. The exact mask size is calibrated for each requested rate.
- The primary outcome is test Macro-F1. Balanced accuracy and ROC-AUC are secondary prediction metrics; MAE/RMSE are calculated only for deliberately hidden test cells. Runtime is recorded by stage.
- The main grid compares mean/mode, median/mode, mixed-type KNN, chained-equation single imputation, and MissForest-style chained forests. XGBoost is also evaluated directly on NaNs. MICE multiple-completion and missingness-indicator results are targeted ablations.
- The targeted MICE ablation uses five stochastic chained-forest completions on Adult and Breast Cancer Wisconsin at 30% MCAR and self-logistic MNAR. Predicted class probabilities are averaged across completions; this is not Rubin's rules for pooling parameter estimates.
- HyperImpute is recorded as excluded from scored results because the current plugin's `transform()` calls its internal `fit_transform()` on the supplied matrix. That would refit on the held-out test fold and violate the train-only imputation rule. Its latest PyPI release is also old and pulls a large optional dependency stack, so it is not installed in the base project environment.
- `--pilot` runs a small, representative subset first. Review its `runtime_estimate.json` before starting the full grid.

## Important interpretation limits

There are four datasets, so cross-dataset statistical tests have low power. Repeated folds are not independent datasets. Results will therefore emphasize paired fold comparisons, uncertainty intervals, and per-dataset plots. The synthetic mechanisms are known by construction; that does not mean a real dataset's actual missingness mechanism can be identified from observed data alone.
