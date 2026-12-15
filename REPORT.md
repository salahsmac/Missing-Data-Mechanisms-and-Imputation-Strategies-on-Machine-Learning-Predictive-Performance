# Research report: missing data and imputation strategies

## 1. Purpose

This project studies how missing values change the predictions of machine-learning models and whether different ways of handling those values make a practical difference. It is a controlled comparison: we start from four tabular datasets, hide known predictor values in planned patterns, and give the same masked data to each method.

The project does not propose a new imputation algorithm. Its research value is a transparent comparison of established approaches across different data types, missingness patterns, prediction models, and missingness rates.

### Main research question

How do missingness mechanisms and rates affect predictive performance, reconstruction accuracy, and computational cost across imputation strategies and native missing-value handling?

### Questions the experiment is designed to answer

1. Does the missingness mechanism change which handling strategy performs best?
2. How does increasing missingness from 10% to 50% affect prediction quality?
3. Do iterative or forest-based methods improve on mean/mode and median/mode baselines?
4. Can XGBoost's handling of numeric NaNs compete with explicit imputation?
5. Do missingness indicators help, particularly when missingness depends on the value?

These are questions, not promised findings. The final analysis must report what the data show, including cases where simple methods perform as well as more complex ones.

## 2. Datasets

| Dataset | Data type and size | Prediction target |
|---|---|---|
| Breast Cancer Wisconsin Diagnostic | 569 rows, 30 continuous predictors | Benign or malignant diagnosis; the ID field is removed |
| Red Wine Quality | 1,599 rows, 11 continuous predictors | Quality score converted to `>= 6` versus `< 6` |
| Dry Bean | 13,611 rows, 16 continuous predictors | Seven bean classes |
| Adult Census Income | 48,842 rows, 6 numeric and 8 categorical predictors | Income of `<=50K` versus `>50K` |

Adult contains original `?` values in workclass, occupation, and native-country. Those values stay missing for all methods. They are not eligible for additional simulated masking and are not counted in reconstruction scores. The requested simulated rate is still calculated against all predictor cells. Adult's supplied train and test files are combined for the common cross-validation design.

Repeated predictor rows are assigned to the same fold. This reduces the risk of a duplicate observation appearing in both training and testing, including repeated rows in the wine, bean, and Adult data.

## 3. Experiment design

The full design uses repeated stratified grouped 5-fold cross-validation with two repeats: ten train/test evaluations per dataset. The grid combines:

- 4 datasets
- 4 missingness mechanisms
- 4 simulated missingness rates: 10%, 20%, 30%, and 50%
- 5 scored imputation methods
- 3 prediction models, plus a native-NaN XGBoost comparison

The grid therefore contains 640 dataset/fold/mechanism/rate conditions. A complete-data reference is also evaluated for every fold. The full run has now completed; see [RESULTS_REPORT.md](RESULTS_REPORT.md) for the empirical findings and interpretation.

### Missingness mechanisms

- **MCAR:** every eligible predictor cell has equal chance of being selected.
- **MAR:** missingness risk depends on an observed driver (`age` for Adult; otherwise the first numeric predictor). The driver stays observed.
- **Threshold MNAR:** high or low numeric values are preferentially hidden, alternating direction by feature. Nominal Adult categories receive outcome-independent risk scores because categories have no natural numeric order.
- **Self-logistic MNAR:** missingness risk changes smoothly with the value itself, with alternating high/low direction across features.

Masks are sampled without replacement to reach the requested number of hidden cells. Each method receives the same train and test masks within a fold-condition. The label is never masked or used to create a mask.

### Missingness handling methods

| Method | Role in this implementation |
|---|---|
| Mean/mode | Numeric mean and categorical most-frequent baseline |
| Median/mode | Numeric median and categorical most-frequent baseline |
| Mixed KNN | Gower-style numeric/nominal distance, 5 neighbors, seeded 384-row training reference sample |
| Iterative | Single chained-equation completion; Bayesian ridge for numeric columns and tree classifiers for categorical columns, 3 iterations |
| MissForest-style | Chained ExtraTrees regression/classification, 20 trees per conditional model, 2 iterations |
| XGBoost native-NaN | Numeric NaNs are passed directly to XGBoost; missing categories are represented as a one-hot missing category |

The forest-based chained imputers are implementations in this project and should be described as MissForest-style rather than as an exact reproduction of a particular third-party package.

HyperImpute is listed in the V2 proposal but excluded from scored results. The available [plugin implementation](https://github.com/vanderschaarlab/hyperimpute/blob/main/src/hyperimpute/plugins/imputers/plugin_hyperimpute.py) refits during `transform()`, which would let the held-out test predictors influence the imputation model. The exclusion is recorded in `outputs/runs/<mode>/tables/method_exclusions.csv`.

### Targeted ablations

The full command also schedules two focused studies on Breast Cancer Wisconsin and Adult at 30% missingness, for MCAR and self-logistic MNAR:

- **Missingness indicators:** mean/mode and MissForest-style imputation, with and without one indicator per actually missing feature; Logistic Regression and Random Forest.
- **Multiple imputation:** five stochastic chained-forest completions; train a prediction model on each completion and average class probabilities. This is a predictive pooling approach, not Rubin's rules for pooling statistical parameter estimates.

## 4. Pipeline and leakage safeguards

```mermaid
flowchart TD
    A[Load and audit four datasets] --> B[Create grouped stratified train/test folds]
    B --> C[Generate shared masks: MCAR, MAR, threshold MNAR, self-logistic MNAR]
    C --> D[Fit each imputer on training predictors only]
    D --> E[Transform training and held-out predictors]
    E --> F[Train Logistic Regression, Random Forest, XGBoost]
    C --> G[Keep raw masked data for native-NaN XGBoost]
    F --> H[Score prediction, reconstruction, and runtime]
    G --> H
    H --> I[Save fold rows, summaries, paired differences, and figures]
```

The outcome is separated from the predictors before mask generation. Imputers and model preprocessing are fitted using only the training fold. The test fold is transformed with those training-fitted choices. Test values are accessed only to create a controlled mask and to measure the reconstruction of those deliberately hidden values.

## 5. Outcomes and analysis

- **Primary prediction metric:** Macro-F1, so minority and majority classes both affect the score.
- **Other prediction metrics:** balanced accuracy and one-vs-rest ROC-AUC.
- **Numeric reconstruction:** MAE, RMSE, and mean feature-scaled RMSE at deliberately hidden test cells only.
- **Categorical reconstruction:** exact category accuracy at deliberately hidden test cells only.
- **Efficiency:** imputer fit time, transform time, model fit time, prediction time, and total pipeline time.

The code saves fold-level paired differences against the complete-data reference and native-NaN baseline, along with means and descriptive intervals. Repeated folds are not independent datasets, and there are only four dataset families, so the report should avoid claims that results generalize to all tabular data.

## 6. What we expect to investigate

These are reasonable expectations to test, not conclusions:

- Prediction may worsen as more cells are hidden, but the size of the change can depend on the dataset and model.
- MCAR may be easier to handle than value-dependent MNAR in some conditions. The experiment is designed to check this rather than assume it.
- KNN and chained forest methods may help when predictors contain useful local or nonlinear relationships, but can cost more time.
- XGBoost may remain competitive when numeric NaNs are supplied directly, especially for tree-based prediction.
- Missingness indicators may add useful signal when the fact that a value is missing is informative.
- The method with the best reconstruction score may not have the best Macro-F1. Accurate value recovery and useful predictions are separate outcomes.
- No method is expected to win every dataset, mechanism, and rate.

## 7. Code and output map

| File | Responsibility |
|---|---|
| `run_experiment.py` | CLI for pilot, full experiment, or ablations-only |
| `config.json` | Seeds, folds, mechanisms, rates, methods, and model budgets |
| `src/data_loading.py` | Reads the four local datasets, converts targets, audits types and duplicate feature rows, builds grouped folds |
| `src/missingness.py` | Creates reproducible MCAR/MAR/MNAR masks with exact requested counts |
| `src/imputers.py` | Simple, KNN, chained, forest, and optional multiple-imputation methods |
| `src/models.py` | Fold-local preprocessing, prediction models, and metrics |
| `src/experiment.py` | Full grid, complete-data reference, native-NaN baseline, checkpoints, and runtime records |
| `src/ablations.py` | Missingness-indicator and multiple-imputation studies |
| `src/analysis.py` | Summary tables, paired comparisons, and PNG/PDF figures |
| `PROTOCOL.md` | Compact methods specification |

Outputs are written under `outputs/runs/pilot/`, `outputs/runs/full/`, and `outputs/ablations/`. The full score and imputation-quality CSVs are the raw records; tables and figures are generated after their run phase completes. Source data remain outside the repository and should be placed in sibling dataset folders as documented in `README.md`.

## 8. Run completion and interpretation

The pilot completed with 140 score rows and no recorded failures. The full grid and both targeted ablations have since completed. The run summary reports 640 completed blocks; all 10,360 prediction rows and all ablation rows are successful. The detailed output audit, findings, and limitations are in [RESULTS_REPORT.md](RESULTS_REPORT.md).

This document remains the design and methods report. Use the results report for observed outcomes; its averages are descriptive, and repeated cross-validation folds are not independent datasets.
