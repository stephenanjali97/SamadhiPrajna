"""
Checks on the wine results
--------------------------
analysis.py reports accuracy from one split. These checks ask whether that
number can be trusted.

1. Repeated cross-validation: 5 folds x 10 repeats on all 178 wines, so the
   estimate does not depend on one lucky split.
2. Label-shuffle test: shuffle the cultivar labels and re-score. If the model
   still scored well on shuffled labels, it would be finding patterns that are
   not there. Real signal should beat shuffled labels by a wide margin.

Run:  python checks.py        Output: checks.txt
"""

from pathlib import Path

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).parent
X, y = load_wine(return_X_y=True)
RANDOM_STATE = 42

models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
}

lines = []


def log(text=""):
    print(text)
    lines.append(str(text))


cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
log("1. Repeated cross-validation (5 folds x 10 repeats, all 178 wines)")
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv)
    log(f"   {name}: mean accuracy {scores.mean():.3f}, worst fold {scores.min():.3f}, best fold {scores.max():.3f}")

log("\n2. Label-shuffle test (100 shuffles, logistic regression)")
score, perm_scores, p_value = permutation_test_score(
    models["Logistic regression"], X, y, cv=5, n_permutations=100, random_state=RANDOM_STATE, n_jobs=1
)
log(f"   Accuracy with real labels:     {score:.3f}")
log(f"   Accuracy with shuffled labels: {perm_scores.mean():.3f} on average (best of 100: {perm_scores.max():.3f})")
log(f"   p-value: {p_value:.3f}")

(OUT / "checks.txt").write_text("\n".join(lines), encoding="utf-8")
