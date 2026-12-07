"""
Predicting Diabetes Progression
-------------------------------
How much of a patient's disease progression after one year can be predicted from
ten baseline measurements?

Dataset: the scikit-learn Diabetes dataset (442 patients; 10 baseline variables;
target = a quantitative measure of disease progression one year later).
It is bundled with scikit-learn, so no download is needed.

Run:  python analysis.py
Outputs: figures/*.png and results.txt
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).parent
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

lines = []


def log(text=""):
    print(text)
    lines.append(str(text))


# ---------------------------------------------------------------- 1. Load data
raw = load_diabetes(as_frame=True)
df = raw.frame.copy()
features = [c for c in df.columns if c != "target"]
log(f"Patients: {len(df)}, baseline variables: {len(features)}")
log(f"Missing values: {int(df.isna().sum().sum())}")
log("\nProgression score (target) summary:")
log(df["target"].describe().round(1).to_string())

# ------------------------------------------------------------ 2. Explore
plt.figure(figsize=(7, 4))
sns.histplot(df["target"], bins=25, kde=True, color="#3b6ea5")
plt.title("Disease progression after one year")
plt.xlabel("Progression score")
plt.tight_layout()
plt.savefig(FIG / "01_target_distribution.png", dpi=150)
plt.close()

corr = df.corr()["target"].drop("target").sort_values()
log("\nCorrelation of each baseline variable with progression:")
log(corr.sort_values(ascending=False).round(2).to_string())

plt.figure(figsize=(7, 4.5))
corr.plot.barh(color=["#b5523b" if v < 0 else "#3b6ea5" for v in corr])
plt.title("Which baseline variables move with progression?")
plt.xlabel("Correlation with progression score")
plt.tight_layout()
plt.savefig(FIG / "02_correlations.png", dpi=150)
plt.close()

# ------------------------------------------------------------- 3. Model it
X, y = df[features], df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE)

models = {
    "Baseline (always predict the average)": DummyRegressor(),
    "Linear regression": LinearRegression(),
    "Ridge regression": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 30))),
    "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE),
    "Gradient boosting": GradientBoostingRegressor(
        n_estimators=150, learning_rate=0.05, max_depth=2, random_state=RANDOM_STATE
    ),
}

cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
log("\nModel comparison (5-fold cross-validation on the training set, R-squared):")
cv_r2 = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")
    cv_r2[name] = scores
    log(f"  {name}: {scores.mean():.3f} (+/- {scores.std():.3f})")

best_name = max((n for n in cv_r2 if not n.startswith("Baseline")), key=lambda n: cv_r2[n].mean())
best = models[best_name].fit(X_train, y_train)
pred = best.predict(X_test)
baseline_mae = mean_absolute_error(y_test, np.full_like(y_test, y_train.mean(), dtype=float))

log(f"\nBest model by cross-validation: {best_name}")
log(f"Held-out test R-squared: {r2_score(y_test, pred):.3f}")
log(f"Held-out test average error: {mean_absolute_error(y_test, pred):.1f} points")
log(f"(Always guessing the average would be off by {baseline_mae:.1f} points)")

# Predicted vs actual
plt.figure(figsize=(5.5, 5.5))
plt.scatter(y_test, pred, alpha=0.7, color="#3b6ea5")
lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
plt.plot(lims, lims, "--", color="grey")
plt.xlabel("Actual progression")
plt.ylabel("Predicted progression")
plt.title(f"{best_name}: predicted vs actual (test set)")
plt.tight_layout()
plt.savefig(FIG / "03_predicted_vs_actual.png", dpi=150)
plt.close()

# ------------------------------------------- 4. What drives the prediction?
ridge = models["Ridge regression"].fit(X_train, y_train)
coefs = pd.Series(ridge[-1].coef_, index=features).sort_values()
log("\nRidge regression coefficients (on standardised variables):")
log(coefs.sort_values(ascending=False).round(1).to_string())

plt.figure(figsize=(7, 4.5))
coefs.plot.barh(color=["#b5523b" if v < 0 else "#3b6ea5" for v in coefs])
plt.title("Ridge regression: what pushes the prediction up or down")
plt.xlabel("Coefficient (per 1 standard deviation)")
plt.tight_layout()
plt.savefig(FIG / "04_ridge_coefficients.png", dpi=150)
plt.close()

(OUT / "results.txt").write_text("\n".join(lines), encoding="utf-8")
print("\nSaved figures to", FIG)
