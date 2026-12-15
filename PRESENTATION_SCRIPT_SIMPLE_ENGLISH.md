# Speaking script — simple English

This script follows the 18-slide simple-English presentation. Read it as a guide; it is fine to use your own words.

## Slide 1: Opening

Hello. My project studies what happens when some information is missing from machine-learning data. I will explain the problem, the experiment, and the main results.

## Slide 2: What problem are we studying?

Many datasets have blank values. We can fill those blanks in different ways. The choice can change the computer's prediction, how well it recovers values, and how long the work takes.

## Slide 3: Questions this study tries to answer

I asked five questions. I wanted to know whether the reason for missing values matters, whether more missing values hurt predictions, and whether advanced methods are worth using. I also checked XGBoost, missing-value flags, and repeated filling.

## Slide 4: The four datasets

I used four public datasets. They cover health, wine, beans, and income. They have different sizes and different prediction tasks. Adult also has some missing entries before our experiment begins.

## Slide 5: How did we make values missing?

To compare the methods fairly, I hid values in four planned ways. Some blanks were random. Some depended on another feature. Others depended on the value being hidden. I tested four rates, from ten percent to fifty percent.

## Slide 6: Ways of handling missing values

I compared simple filling, filling from similar rows, repeated prediction-based filling, and tree-based filling. I also tested XGBoost with blank numbers left in the data. The prediction models were Logistic Regression, Random Forest, and XGBoost.

## Slide 7: The experiment steps

First, the program checked the data and made five groups. It repeated this split twice, so each dataset had ten evaluations. Then it hid some feature values. Each filling method learned from training data only. Finally, the models made predictions and the program saved scores and run times.

## Slide 8: What did we measure?

I measured three things. For prediction, I used Macro-F1 as the main score, plus balanced accuracy and ROC-AUC. I also checked whether hidden values were filled correctly and how long each method took. All six hundred forty main experiment groups finished, and all prediction results succeeded.

## Slide 9: Finding 1: more missing values lowered prediction scores

This graph compares each run with the same data split before extra values were hidden. The average drop was about 0.01 points at ten percent missing and about 0.07 at fifty percent. At fifty percent, Adult and Red Wine had the biggest drops. Breast Cancer had the smallest drop.

## Slide 10: Finding 2: no one filling method won every time

The left side counts how often each method had the best average score. Iterative filling led in eighty of the one hundred ninety-two cases. Tree-based filling led in fifty-nine. Simple average filling also won in some cases, so no method won everywhere.

## Slide 11: Finding 3: XGBoost can handle blank numbers directly

This figure compares filling missing values first with giving the blanks to XGBoost. The differences are small overall, and the answer changes by dataset. Using XGBoost directly can be a good choice, but it is not always the best choice.

## Slide 12: Finding 4: some methods filled Adult categories better

Here I check only values that we hid on purpose. The iterative and tree-based methods recovered more Adult categories correctly than filling every blank with the most common category. Recovery became harder when more values were hidden.

## Slide 13: Extra checks: missing-value flags and repeated filling

A missing-value flag tells the model that a value was blank. This helped on Adult but did not help every model on Breast Cancer. Using five filled copies helped some Adult Random Forest results, but it was not a clear overall improvement.

## Slide 14: Finding 5: better filling can take more time

Simple filling was the fastest. Tree-based filling took longer on the middle run in this experiment. Using five filled copies took several minutes for an Adult condition. So a small score gain may not always be worth the extra time.

## Slide 15: What are the short answers?

In short, the missing-value pattern mattered. More missing values usually lowered scores. Iterative and tree-based filling often did well, and XGBoost could also handle blanks directly. Extra flags and repeated filling helped only in some cases.

## Slide 16: What should we be careful about?

This project tested four datasets and planned missing-value patterns. Real data may be different. The repeated train and test splits also overlap, so they are not fully independent. The results should guide comparisons, not be treated as a rule for every dataset.

## Slide 17: Sources and references

These are the data and method sources used in the project. The datasets come from the UCI Machine Learning Repository. The papers and book explain chained filling, forest filling, and missing-data analysis.

## Slide 18: Main message

The main message is that missing values can change predictions and run time. The best method depends on the dataset and on what matters most. Thank you. I am happy to answer questions.
