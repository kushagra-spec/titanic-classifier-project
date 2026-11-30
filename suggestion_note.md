# Suggestion note

## Ready-to-paste submission text

I built a first machine learning classifier to predict whether a Titanic passenger survived from their class, sex, age and fare. I used the public Titanic dataset from seaborn, kept the five columns required by the guide and dropped the 177 rows with missing age, leaving 714 passengers. I encoded sex as 1 for female and 0 for male, then used a stratified 80/20 split with random_state=42, giving 571 training rows and 143 test rows. The baseline always guesses the majority outcome, "did not survive", and scores 59.4% accuracy. A DecisionTreeClassifier with max_depth=4 scores 79.7% on the unseen test set, beating the baseline by 20.3 percentage points. The confusion matrix shows 72 true negatives, 13 false positives, 16 false negatives and 42 true positives, so the model gets 114 of 143 passengers right but misses 16 survivors. Sex has the highest feature importance at 54.5%, followed by passenger class at 23.5%. When I tested depths from 1 to 12, depth 3 was best on the test set at 81.1%, while depth 12 reached 96.9% on training data but fell to 77.6% on test data, which shows overfitting. The main limitations are the small test set, the rows dropped for missing age, and the fact that only four features were used. The notebook runs top to bottom without errors and the write-up is linked here.

## What is already strong

- The prediction sentence is written before the analysis, with the target and four features named.
- The split uses `test_size=0.2`, `random_state=42` and `stratify=y`; train and test indices do not overlap.
- The baseline is calculated and the model clearly beats it.
- Accuracy, all four confusion-matrix cells, precision, recall and F1 are reported.
- The depth sweep shows training and test accuracy separately and explains overfitting.

## Suggestions to strengthen it further

1. **Add a second model.** Compare the tree with logistic regression or a random forest on the same split; report which has better test accuracy and recall.
2. **Handle missing age instead of dropping it.** Median or group-based imputation keeps the 177 dropped rows and lets you show whether accuracy changes.
3. **Use cross-validation for the depth sweep.** A single 143-row test set is noisy; 5-fold cross-validation on the training set gives a more stable depth choice.
4. **Add richer features.** Family size (`sibsp + parch + 1`) and title from `name` often improve survival prediction, but they must be added before the split to avoid leakage.
5. **Tune for recall if survivors matter most.** A rescue-focused use case should penalise the 16 false negatives more than the 13 false positives; show the precision/recall trade-off.

## Demo

Rendered notebook: https://raw.githack.com/kushagra-spec/titanic-classifier-project/main/titanic_classifier.html

Dashboard image: https://raw.githubusercontent.com/kushagra-spec/titanic-classifier-project/main/titanic_model_overview.png
