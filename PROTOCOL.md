# Experiment protocol

## Research question

How do missing-data mechanisms and rates affect predictive performance, reconstruction accuracy, and computational cost across imputation strategies and native missing-value handling?

## Datasets and targets

| Dataset | Predictors used | Prediction target |
|---|---:|---|
| Breast Cancer Wisconsin Diagnostic | 30 continuous features; identifier removed | Diagnosis: benign vs malignant |
| Red Wine Quality | 11 continuous features | Binary: quality `>= 6` vs `< 6` |
| Dry Bean | 16 continuous features | Seven bean classes |
| Adult Census Income | 6 continuous + 8 categorical features | Income: `<=50K` vs `>50K` |

Adult's supplied train and test files are combined for a common repeated-CV protocol. Its original `?` values in workclass, occupation, and native-country remain missing. Identical predictor rows are assigned to the same fold for every dataset, including Adult's duplicate and conflicting feature rows.

## Validation and leakage control

The main grid uses repeated stratified grouped 5-fold cross-validation with two repeats. Groups are hashes of the predictor rows, so duplicate feature rows cannot occur on both sides of a fold. The pilot uses one grouped 75/25 split.

All imputers and model preprocessing are fitted on training predictors only. Each fold-condition receives one synthetic train mask and one synthetic test mask; every imputation method sees those same masked matrices. Test predictor values are used only to construct the requested simulation mask and score the deliberately hidden values. Labels are never included in mask generation or imputation.

## Missingness generation

Rates are 10%, 20%, 30%, and 50% of all predictor cells. Adult's pre-existing `?` cells are not eligible for synthetic masking and are not scored as reconstructed values; the requested count of additional synthetic masks is still based on the total predictor-cell count. Masks are sampled without replacement to hit each target count exactly.

- **MCAR:** uniform selection over eligible cells.
- **MAR:** cell risk increases with the observed driver feature (`age` for Adult; otherwise the first numeric feature). The driver is never masked. Risk weights are `exp(0.9 z)` using training-fold scale estimates.
- **Threshold MNAR:** numeric feature directions alternate between hiding high values above the 80th percentile and low values below the 20th percentile. For nominal categories, an outcome-independent stable hash gives each category a risk score. Extreme cells receive 16x sampling weight; other eligible cells receive 1x.
- **Self-logistic MNAR:** numeric cells use `1 + 12 sigmoid(s z)`, with alternating feature direction `s`. Nominal categories use a stable category score transformed by a logistic risk curve. Weighted sampling is calibrated to the exact target count.

For Adult, categorical MNAR score ordering is a simulation device because nominal categories do not have a natural numeric order. Results for this mechanism should be interpreted as value-dependent category selection, not as a meaningful ordinal relationship between categories.

## Missing-data handling and predictive models

The main imputation comparison uses:

1. Mean for numeric and most-frequent for categorical columns.
2. Median for numeric and most-frequent for categorical columns.
3. Mixed-type Gower-style KNN, 5 neighbors, using a seeded 384-row training reference sample.
4. Single chained-equation imputation, with Bayesian ridge for numeric columns and tree classifiers for categorical columns, for three iterations.
5. MissForest-style chained ExtraTrees models, 20 trees per conditional model and two iterations.

Each imputed matrix is evaluated with Logistic Regression, Random Forest, and XGBoost. Model settings are fixed across missingness conditions. XGBoost also receives masked data directly as a native-missing baseline: numeric NaNs remain NaN, while categorical missingness is represented as a dedicated one-hot category.

HyperImpute is excluded from scored results. The current plugin's `transform()` calls an internal `fit_transform()` on the supplied matrix, so transforming held-out rows would refit on test predictors. The exclusion and reason are written to `outputs/runs/<mode>/tables/method_exclusions.csv`.

## Targeted ablations

- **Missingness indicators:** Adult and Breast Cancer Wisconsin; 30% MCAR and self-logistic MNAR; mean/mode and MissForest-style imputation; Logistic Regression and Random Forest. Indicators mark every actually missing predictor value, including Adult's original `?` cells.
- **Multiple imputation:** Adult and Breast Cancer Wisconsin; 30% MCAR and self-logistic MNAR; five stochastic chained-forest completions; Logistic Regression and Random Forest trained per completion; class probabilities averaged. This is predictive probability averaging, not Rubin's parameter-pooling rules.

## Outcomes

- **Primary:** test Macro-F1.
- **Prediction secondary:** balanced accuracy and one-vs-rest ROC-AUC.
- **Reconstruction:** numeric MAE, RMSE, and mean feature-scaled RMSE; categorical exact-value accuracy. These scores use only synthetic test-mask positions where the original values are known.
- **Efficiency:** imputer fit, imputer transform, model fit, prediction, and total fold-pipeline seconds.

Per-condition means and fold-score intervals are descriptive. Repeated folds are not independent datasets, and four datasets do not support strong universal claims or a powerful cross-dataset ranking test. The results should be reported as a controlled benchmark on these four datasets.
