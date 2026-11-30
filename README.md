# Titanic Classifier — InternCircle Project 04

First supervised machine learning classifier: predict Titanic survival from class, sex, age and fare using a decision tree, compare it with a majority-class baseline, and check overfitting across tree depths.

![Dashboard](titanic_model_overview.png)

**Data:** public Titanic dataset from `sns.load_dataset('titanic')`. The five guide columns were kept; 177 rows with missing age were dropped, leaving 714 passengers. No private customer data is used.

## Files

- [titanic_classifier.ipynb](titanic_classifier.ipynb) — executed notebook with the full train/test pipeline, baseline, evaluation and depth sweep.
- [titanic_classifier.html](titanic_classifier.html) — exported HTML report.
- [titanic_model_overview.png](titanic_model_overview.png) — 2×2 dashboard at 150 dpi.
- [write_up.md](write_up.md) — short results write-up with limitations.
- [suggestion_note.md](suggestion_note.md) — ready-to-paste submission text and improvement ideas.
- [Live demo](https://raw.githack.com/kushagra-spec/titanic-classifier-project/main/titanic_classifier.html) — rendered notebook preview.

## Headline numbers

1. Baseline: **59.4%**; depth-4 decision tree: **79.7%** on 143 held-out passengers — a **+20.3 point** lift.
2. Confusion matrix: 72 true negatives, 13 false positives, 16 false negatives, 42 true positives; 114 of 143 correct.
3. Feature importance: sex **54.5%**, pclass **23.5%**, age 13.8%, fare 8.2%.
4. Best test depth: **3 (81.1%)**; depth 12 reaches 96.9% on training but falls to 77.6% on test — overfitting.
