# Correct SHAP values for XGBoost dropout models

This repository is an independent project based on [shap](https://github.com/shap/shap) (MIT License). It is not an official shap repository. Almost all of the code is shap's; this project adds the fix, tests and validation script described here.

## The bug

XGBoost can train with dropout (DART): in each round some earlier trees are left out, and trees are then rescaled. Every tree ends up with a weight, and a raw prediction is

```text
base score + sum of (tree weight * tree output)
```

When background data is passed, `shap.TreeExplainer` reads the trees from the saved model and does its own calculation. It read the leaf values but not the tree weights, so it explained a different model from the one making the predictions. The SHAP values did not add up to the prediction, and the values of individual features were wrong.

Without background data the results were already correct, because shap then uses XGBoost's own SHAP calculation.

## The fix

The loader in [`shap/explainers/_tree.py`](../shap/explainers/_tree.py) now multiplies each tree's leaf values by the tree's weight. SHAP values are linear in the leaf values, so no other step has to change.

XGBoost stores the weights (`weight_drop`) in one of two places, and the loader handles both:

| XGBoost versions tested | Location |
|---|---|
| 1.7.6, 2.0.3, 2.1.4, 3.0.5, 3.1.3, 3.2.0 | dart booster |
| 3.5.0 | tree model, also for `booster="gbtree"` with `rate_drop` |

## Results

[`check_dropout_shap.py`](check_dropout_shap.py) trains 14 models and measures two errors:

- **Additivity:** SHAP values plus the expected value, compared with XGBoost's raw prediction.
- **Brute force:** each SHAP value, compared with the Shapley value computed from XGBoost's predictions over all feature subsets, for three rows per model.

Selected results with XGBoost 3.5.0:

| Model | Additivity, before | Additivity, after | Brute force, before | Brute force, after |
|---|---|---|---|---|
| No dropout | 1.0e-06 | 1.0e-06 | 2.1e-07 | 2.1e-07 |
| `rate_drop=0.1` | 1.7 | 1.2e-06 | 1.0 | 2.5e-07 |
| `rate_drop=0.5` | 11 | 8.0e-07 | 5.2 | 9.7e-08 |
| `rate_drop=0.9` | 18 | 2.2e-07 | 8.9 | 6.5e-08 |
| 100 trees | 63 | 8.8e-07 | 29 | 2.8e-07 |
| Binary | 5.9 | 2.0e-07 | 5.1 | 1.5e-07 |
| Multiclass | 4.9 | 1.3e-07 | 4.9 | 6.7e-08 |

Across all seven XGBoost versions, the largest error is 1.2e-06 with the fix, and at least 63 without it.

## Run it

From the repository root (building shap needs a C++ compiler):

```bash
pip install . xgboost pytest pytest-mpl pytest-cov matplotlib ipython
python dropout_fix/check_dropout_shap.py
pytest --import-mode=append tests/explainers/test_tree.py -k dropout
```

The regression test, `test_xgboost_dropout_tree_weights`, covers regression, binary and multiclass models with both `normalize_type` options. All six cases fail without the fix.

## Limits

- Models with `num_parallel_tree > 1` are not supported by shap when background data is passed, with or without this fix.
- The automated tests use one XGBoost version. The other versions were checked with the script.

Developed with help from Claude Code.
