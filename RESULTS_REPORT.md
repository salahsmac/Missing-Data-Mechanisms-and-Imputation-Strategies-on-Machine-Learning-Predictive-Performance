# Full-run results report

**Project:** Missing Data Mechanisms and Imputation Strategies on Machine-Learning Predictive Performance  
**Run status:** Complete  
**Report date:** 15 December 2026

## Executive summary

The full experiment completed all 640 dataset–fold–mechanism–rate blocks. All 10,360 prediction records have status `ok`. The two targeted ablations also completed: 320 missingness-indicator records and 80 multiple-completion records, all successful.

The clearest result is a rate effect: predictive performance decreased as more predictor cells were hidden. Averaged across datasets, mechanisms, five explicit imputers, and three prediction models, the paired Macro-F1 difference from the complete-data reference changed from **−0.009 at 10% missingness** to **−0.069 at 50%**. The impact varied by dataset: at 50%, the mean paired loss was −0.103 for Adult and −0.096 for Red Wine, compared with −0.050 for Dry Bean and −0.026 for Breast Cancer Wisconsin.

Iterative and forest-chained methods were the strongest explicit imputers overall, but neither was best everywhere. Native-NaN XGBoost was competitive with explicit imputation. Missingness indicators helped Adult but not Breast Cancer Wisconsin, while five-completion pooling had mixed predictive effects and substantially higher runtime. These are descriptive findings for this design, not universal rankings.

## 1. Research problem and purpose

Incomplete predictors are common in tabular data, but the effect of missing values depends partly on how they became missing. A simple fill value can be fast and adequate in one dataset, while a more involved method can help in another. Imputation accuracy alone cannot determine which method is preferable because recovering values and making useful predictions are related but different goals.

This study compares established missing-data handling strategies under controlled masking. It measures predictive quality, recovery of deliberately hidden test values, and computation time across four datasets, four missingness mechanisms, and four masking rates. It is a comparative study, not a proposal for a new imputation algorithm.

## 2. Experiment design

### Datasets and targets

| Dataset | Rows | Predictors | Classification target |
|---|---:|---|---|
| Breast Cancer Wisconsin (Diagnostic) | 569 | 30 numeric | Benign vs malignant |
| Red Wine Quality | 1,599 | 11 numeric | Quality ≥6 vs <6 |
| Dry Bean | 13,611 | 16 numeric | Seven bean classes |
| Adult Census Income | 48,842 | 6 numeric, 8 categorical | Income ≤50K vs >50K |

Adult has 6,465 original `?` cells in categorical features. They remain missing for every method, are not eligible for added synthetic masking, and are excluded from imputation-recovery scoring. The source train and test partitions are combined for the shared cross-validation design.

In this report, the “complete-data reference” means no additional simulated masking. For Adult, it still contains the source dataset’s natural `?` values, so the reported Adult performance loss isolates the added synthetic missingness on top of that existing incompleteness.

### Missingness conditions

The experiment uses MCAR, MAR, threshold MNAR, and self-logistic MNAR masks at 10%, 20%, 30%, and 50%. Masks are applied to predictors, calibrated to the requested cell count, and shared across the compared methods. The target is never masked or used to generate the masks. Repeated stratified grouped 5-fold cross-validation with two repeats produces ten train/test evaluations per dataset. Identical predictor rows are kept in the same fold.

### Methods and outcomes

Five explicit imputers were scored: mean/mode, median/mode, mixed-type Gower-style KNN, iterative chained single imputation, and a project implementation of MissForest-style chained ExtraTrees. XGBoost was also evaluated with numeric NaNs passed directly. Logistic Regression, Random Forest, and XGBoost are the prediction models. HyperImpute was excluded because the available transform implementation refits on supplied data, which risks fitting on held-out predictors.

Macro-F1 is the primary predictive metric; balanced accuracy and ROC-AUC are secondary. Numeric recovery uses MAE, RMSE, and feature-scaled RMSE on deliberately hidden test cells. Categorical recovery uses exact category accuracy. Fit, transform, model-fit, prediction, and total times are recorded.

## 3. Completion and output validation

The run summary reports **640/640 blocks** and about **458.8 minutes** of full-grid runtime. The expected prediction-row count is 10,360: 9,600 explicit-imputer/model evaluations, 640 native-NaN XGBoost evaluations, and 120 complete-data reference evaluations. All 10,360 prediction rows are successful.

The raw imputation-quality file contains 5,170 rows but only **3,200 unique dataset/fold/mechanism/rate/imputer conditions**. Some condition metrics are recorded more than once; the recovery metrics match within each unique condition, while timing fields can vary. The corrected imputation summary and figures count each unique condition once. The raw CSV is retained for provenance. The indicator and multiple-completion ablations contain 320 and 80 successful prediction rows, respectively.

## 4. Main findings

### Finding 1: increasing the masking rate lowered Macro-F1

The mean paired Macro-F1 differences from the complete-data reference were:

| Masking rate | Mean paired Macro-F1 difference |
|---:|---:|
| 10% | −0.009 |
| 20% | −0.020 |
| 30% | −0.032 |
| 50% | −0.069 |

These averages pool fold-level comparisons across five imputers, three prediction models, four mechanisms, and four datasets. At every dataset the loss was larger at 50% than at 10%; Adult and Red Wine were the most affected in this experiment, while Breast Cancer Wisconsin was least affected.

![Mean paired Macro-F1 change by dataset and missingness rate](report_figures/macro_f1_gap_by_rate.png)

### Finding 2: iterative and forest-chained methods led most often, but rankings depended on context

Across the 192 dataset × mechanism × rate × prediction-model configurations, the explicit method with the highest mean Macro-F1 was iterative in 80 configurations and forest-chained in 59. Mean/mode led in 35, median/mode in 14, and mixed KNN in 4. Across all paired conditions, iterative and forest-chained methods had mean differences of about −0.028 from the complete-data reference, compared with −0.035 for mean/mode, −0.037 for median/mode, and −0.036 for mixed KNN.

The difference between iterative and forest-chained averages is very small. These results support saying that both were strong options in this experiment, not that one is reliably superior. Simple mean/mode was competitive in some Adult tree-model conditions, and the strongest method varied by dataset and predictor.

![Method win counts and paired differences](report_figures/method_performance_summary.png)

### Finding 3: missingness mechanism changed the impact and method ranking

Threshold MNAR had the largest average paired loss across mechanisms (about −0.037), closely followed by MAR (about −0.036). MCAR (about −0.029) and self-logistic MNAR (about −0.029) had smaller pooled losses. These averages conceal dataset differences: MAR’s larger pooled impact was influenced by the specific driver-feature and dataset combinations used here. The winner counts also varied by mechanism: forest-chained led most often under self-logistic MNAR, while iterative led most often under MAR and MCAR.

### Finding 4: native-NaN XGBoost was competitive

Across 640 paired XGBoost conditions, explicit methods minus native-NaN XGBoost averaged −0.0016 for iterative, −0.0025 for forest-chained, −0.0030 for mean/mode, −0.0048 for median/mode, and −0.0075 for mixed KNN. Thus, native-NaN XGBoost was slightly ahead on average. The direction depended on dataset: iterative and forest-chained methods did better on average for Breast Cancer Wisconsin and Dry Bean, while native XGBoost was stronger on Adult and Red Wine.

![Paired XGBoost comparison by dataset](report_figures/xgboost_native_vs_imputation.png)

### Finding 5: reconstruction depended on feature type and dataset

On Adult categorical predictors, iterative and forest-chained methods recovered about 0.764 of deliberately hidden categories at 10% masking, compared with 0.577 for mode fill. At 50% masking, recovery fell to about 0.59 for chained methods and 0.46 for mode fill. Mixed KNN was between those approaches. For numeric recovery averaged across rates and mechanisms, forest-chained was best on Dry Bean (scaled RMSE 0.096) and Red Wine (0.289); iterative was best on Breast Cancer Wisconsin (0.165); median/mode was marginally best on Adult numeric fields (0.646).

This illustrates why imputation accuracy and prediction performance need separate reporting. A method can recover some feature types well without winning on Macro-F1.

![Adult categorical recovery accuracy by masking rate](report_figures/adult_categorical_recovery.png)

### Finding 6: indicators helped Adult; multiple completion had mixed gains

Missingness indicators increased mean Macro-F1 by about 0.007 for both Adult Logistic Regression and Random Forest. In Breast Cancer Wisconsin the average effect was negative for Logistic Regression (−0.013) and close to zero for Random Forest (−0.001). Indicators therefore helped when missingness itself carried useful signal in Adult, but did not provide a consistent benefit across datasets.

The five-completion MICE-style predictive pooling ablation was mixed. Relative to single forest-chained imputation, it improved Adult Random Forest by about 0.006–0.008 Macro-F1 in the two tested mechanisms, but reduced scores in most Breast Cancer comparisons. Across all 80 paired ablation rows its mean change was −0.0017, with 36 wins, 41 losses, and 3 ties. This was predictive probability averaging, not Rubin’s rules for statistical parameter pooling.

![Paired Macro-F1 effect of missingness indicators](report_figures/indicator_ablation_effect.png)

### Finding 7: method quality came with runtime trade-offs

Median total pipeline time per score row was about 0.31 seconds for simple fills, 0.47 seconds for iterative, 1.49 seconds for mixed KNN, and 5.42 seconds for forest-chained imputation. Native-NaN XGBoost had a median of 1.13 seconds. The Adult five-completion ablation averaged about 214 seconds of fitting plus 52 seconds of transformation per condition. These times depend on the hardware, dataset size, and model; they describe this run rather than a universal benchmark.

![Median evaluation time by strategy](report_figures/runtime_median_by_method.png)

## 5. Answers to the research questions

| Research question | Answer supported by the run |
|---|---|
| Does mechanism change which strategy performs best? | Yes. Mean impact and winning method varied by mechanism and dataset. Threshold MNAR had the largest pooled loss, close to MAR. |
| How does 10% to 50% missingness affect performance? | Mean paired Macro-F1 loss grew from −0.009 to −0.069 against the complete-data reference. |
| Do iterative or forest methods improve on simple baselines? | Often, in this design. They were the two most frequent explicit-method leaders, with dataset-specific exceptions. |
| Can native-NaN XGBoost compete with imputation? | Yes. It was slightly ahead on average, while iterative/forest imputation led on two datasets. |
| Do indicators or multiple completion help? | Sometimes. Indicators helped Adult, not WDBC. Multiple completion helped selected Adult Random Forest conditions but had no consistent overall gain. |

## 6. Interpretation limits

There are only four dataset families. The folds overlap in their training data and must not be treated as independent datasets. The generated 95% intervals in condition summaries are descriptive fold intervals, not corrected hypothesis tests; this report makes no formal significance claims. Synthetic MCAR/MAR/MNAR designs reveal what happens under the specified masks, but do not identify the mechanism in an observed real dataset. The project’s chained forest implementation is MissForest-style, not a claim of exact third-party package replication.

The report’s averages summarize a large factorial design and can hide interactions. For practical decisions, inspect the matching dataset, prediction model, mechanism, and rate rather than using a single global method ranking.

## 7. Output files

- `outputs/runs/full/full_scores.csv`: fold-level predictive metrics and runtime.
- `outputs/runs/full/full_imputation_quality.csv`: masked-value recovery and imputation runtime records (raw rows; repeated condition metrics are deduplicated in summaries).
- `outputs/runs/full/tables/`: dataset audit, per-condition summaries, paired differences, and runtime summaries.
- `outputs/runs/full/figures/`: original full-grid PNG/PDF figures.
- `outputs/ablations/`: indicator and multiple-completion results, tables, and figures.
- `report_figures/`: concise report and presentation figures in PNG and PDF.
- `Research_Presentation_Full_Run_Results.pptx`: teacher-facing presentation based on completed outputs.

The `outputs/` directory is local and excluded from Git; the report, presentation, figure set, and figure-generation script are included in the project repository.
