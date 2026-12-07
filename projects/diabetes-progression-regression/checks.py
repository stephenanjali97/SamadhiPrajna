"""
Checks on the diabetes results
------------------------------
analysis.py reports a test R-squared from one train/test split. These checks ask
whether that figure was a lucky split.

1. Repeated cross-validation: 5 folds x 10 repeats on all 442 patients, for the
   linear model and the random forest.
2. Many random splits: re-run the 75/25 split 50 times with different random
   seeds and look at how much the test R-squared moves.

Run:  python checks.py        Output: checks.txt
"""

from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold, cross_val_score, train_test_split

OUT = Path(__file__).parent
X, y = load_diabetes(return_X_y=True)
RANDOM_STATE = 42

lines = []


def log(text=""):
    print(text)
    lines.append(str(text))


models = {
    "Linear regression": LinearRegression(),
    "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=1),
}

cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
log("1. Repeated cross-validation (5 folds x 10 repeats, all 442 patients), R-squared")
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="r2")
    log(f"   {name}: mean {scores.mean():.3f}, worst fold {scores.min():.3f}, best fold {scores.max():.3f}")

log("\n2. Linear regression on 50 different random 75/25 splits, test R-squared")
r2s = []
for seed in range(50):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed)
    r2s.append(r2_score(y_te, LinearRegression().fit(X_tr, y_tr).predict(X_te)))
r2s = np.array(r2s)
log(f"   mean {r2s.mean():.3f}, middle 90% of splits between {np.percentile(r2s, 5):.3f} and {np.percentile(r2s, 95):.3f}")

(OUT / "checks.txt").write_text("\n".join(lines), encoding="utf-8")
