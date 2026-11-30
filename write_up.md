# Project 04 — First Machine Learning Classifier: Results and Limitations

**Prediction sentence:** Predict whether a passenger survived from their class, sex, age and fare. `survived` is the target; `pclass`, `sex`, `age` and `fare` are the features.

**Data:** Public Titanic dataset loaded with `sns.load_dataset('titanic')`. The guide's five columns were kept, and the 177 rows with missing age were dropped, leaving **714 passengers**. `sex` was encoded as 1 = female and 0 = male. This is a historical public dataset, not private customer data.

**Method:** A stratified 80/20 split with `random_state=42` produced **571 training rows** and **143 test rows** with similar survival rates. The baseline always predicts the majority class ("did not survive"). The model is `DecisionTreeClassifier(max_depth=4, random_state=42)`, fitted on the training set only. The test set was used once for evaluation.

## Results

| Metric | Value |
| --- | --- |
| Baseline accuracy | **59.4%** |
| Decision tree accuracy | **79.7%** |
| Lift over baseline | **+20.3 percentage points** |
| Classification error rate | 20.3% |
| Precision for survivors | 76.4% |
| Recall for survivors | 72.4% |
| F1 for survivors | 74.3% |

The model is useful because it clearly beats the 59.4% baseline. MSE is not reported because it is a regression metric; for this classifier, accuracy, the confusion matrix, precision, recall and F1 are the right measures.

## Confusion matrix

Rows are actual outcomes and columns are predicted outcomes.

|  | Predicted: did not survive | Predicted: survived |
| --- | --- | --- |
| **Actual: did not survive** | 72 true negatives | 13 false positives |
| **Actual: survived** | 16 false negatives | 42 true positives |

The tree classifies **114 of 143** test passengers correctly. It correctly finds 42 of the 58 survivors, but misses 16 survivors. Accuracy alone hides those misses, so the confusion matrix matters.

## Feature importance and overfitting

`model.feature_importances_` ranks **sex at 54.5%**, **passenger class at 23.5%**, age at 13.8% and fare at 8.2%. Sex and class drive most of the tree's decisions.

Testing `max_depth` from 1 to 12 shows the best test accuracy at **depth 3 (81.1%)**. At depth 12, training accuracy rises to **96.9%** but test accuracy falls to **77.6%**. Very deep trees memorise noise in the training data and generalise worse to unseen passengers — a clear example of overfitting.

## Limitations

1. The test set has only **143 passengers**, so a few individual cases move accuracy by several percentage points.
2. **177 of 891 rows (19.9%)** were dropped because age was missing; the remaining passengers may not represent everyone.
3. Only four features were used. Family size, title, port of embarkation and ticket group are not in the model.
4. Accuracy is misleading on an imbalanced target: 59.4% can be achieved by always guessing "did not survive".
5. This is a historical dataset and a small decision tree, not a production safety or rescue system.

## Conclusion

The depth-4 tree is a successful first classifier: it beats the baseline by 20.3 points and correctly handles most test passengers. The depth sweep also shows why a more complex tree is not automatically better.

**Notebook:** [titanic_classifier.ipynb](titanic_classifier.ipynb) · **Live demo:** https://raw.githack.com/kushagra-spec/titanic-classifier-project/main/titanic_classifier.html · **Dashboard:** [titanic_model_overview.png](titanic_model_overview.png)
