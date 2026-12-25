"""Check TreeExplainer on XGBoost dropout models against brute-force Shapley values.

For each model, two errors are reported:

- additivity: SHAP values plus the expected value, compared with XGBoost's raw prediction (all rows)
- brute force: each SHAP value, compared with the Shapley value computed directly from
  XGBoost's predictions over all feature subsets (three rows)

Usage: python check_dropout_shap.py
The exit code is 1 if any error is above the tolerance.
"""

import itertools
import math
import sys

import numpy as np
import xgboost

import shap

TOLERANCE = 1e-4
ROWS = (60, 120, 199)

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 4)).astype(np.float32)
y = 2 * X[:, 0] + X[:, 1] * X[:, 2]


def train(rounds=20, label=y, **params):
    defaults = {"booster": "dart", "rate_drop": 0.5, "max_depth": 3, "objective": "reg:squarederror", "seed": 0}
    return xgboost.train({**defaults, **params}, xgboost.DMatrix(X, label=label), num_boost_round=rounds)


def margin(model, data):
    return model.predict(xgboost.DMatrix(data), output_margin=True).astype(float)


def brute_force_shapley(model, x, background):
    """Interventional Shapley values from the definition, using only model predictions."""
    n = len(x)
    value = {}
    for size in range(n + 1):
        for subset in itertools.combinations(range(n), size):
            data = background.copy()
            data[:, list(subset)] = x[list(subset)]
            value[subset] = margin(model, data).mean(0)
    phi = []
    for i in range(n):
        total = 0.0
        for subset in value:
            if i not in subset:
                weight = math.factorial(len(subset)) * math.factorial(n - len(subset) - 1) / math.factorial(n)
                total = total + weight * (value[tuple(sorted((*subset, i)))] - value[subset])
        phi.append(total)
    return np.array(phi)


def errors(model, n_background=50):
    background = X[:n_background]
    explainer = shap.TreeExplainer(model, background)
    shap_values = explainer.shap_values(X, check_additivity=False)
    additivity = np.abs(shap_values.sum(1) + explainer.expected_value - margin(model, X)).max()
    brute_force = max(np.abs(shap_values[i] - brute_force_shapley(model, X[i], background)).max() for i in ROWS)
    return additivity, brute_force


def main():
    cases = {
        "no dropout": (train(rate_drop=0), 50),
        "rate_drop=0.1": (train(rate_drop=0.1), 50),
        "rate_drop=0.5": (train(), 50),
        "rate_drop=0.9": (train(rate_drop=0.9), 50),
        "5 trees": (train(5), 50),
        "100 trees": (train(100), 50),
        "max_depth=6": (train(max_depth=6), 50),
        "1 background row": (train(), 1),
        "100 background rows": (train(), 100),
        "normalize_type=forest": (train(normalize_type="forest"), 50),
        "weighted, one_drop, skip_drop": (train(sample_type="weighted", one_drop=1, skip_drop=0.3), 50),
        "binary": (train(objective="binary:logistic", label=(y > 0).astype(int)), 50),
        "multiclass": (train(objective="multi:softprob", num_class=3, label=np.digitize(y, [-1, 1])), 50),
        "poisson": (train(objective="count:poisson", label=np.exp(y / 3)), 50),
    }
    print(f"xgboost {xgboost.__version__}")
    print(f"{'model':<32}{'additivity':>12}{'brute force':>13}")
    worst = 0.0
    for name, (model, n_background) in cases.items():
        additivity, brute_force = errors(model, n_background)
        worst = max(worst, additivity, brute_force)
        print(f"{name:<32}{additivity:>12.1e}{brute_force:>13.1e}")
    print(f"{'PASS' if worst < TOLERANCE else 'FAIL'}: largest error {worst:.1e}")
    return int(worst >= TOLERANCE)


if __name__ == "__main__":
    sys.exit(main())
