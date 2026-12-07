"""
Wine Chemistry Analysis
-----------------------
Can the chemical makeup of a wine tell us which grape cultivar it came from?

Dataset: the UCI Wine dataset (178 wines, 13 chemical measurements, 3 cultivars),
bundled with scikit-learn, so no download is needed.

Run:  python analysis.py
Outputs: figures/*.png and results.txt
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).parent
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

# ---------------------------------------------------------------- 1. Load data
raw = load_wine(as_frame=True)
df = raw.frame.copy()
df["cultivar"] = df["target"].map({0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"})
features = list(raw.feature_names)

lines = []  # everything we want to save in results.txt


def log(text=""):
    print(text)
    lines.append(str(text))


log(f"Rows: {df.shape[0]}, chemical features: {len(features)}")
log(f"Missing values: {int(df[features].isna().sum().sum())}")
log("Wines per cultivar:")
log(df["cultivar"].value_counts().sort_index().to_string())

# ------------------------------------------------- 2. Explore: how do they differ?
means = df.groupby("cultivar")[features].mean().round(2)
log("\nAverage of each measurement by cultivar:")
log(means.T.to_string())

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df[features].corr(), cmap="vlag", center=0, annot=False, square=True)
plt.title("How the chemical measurements relate to each other")
plt.tight_layout()
plt.savefig(FIG / "01_correlation_heatmap.png", dpi=150)
plt.close()

# Which single measurements separate the cultivars best? (ANOVA-style: spread between
# group means relative to spread inside groups)
def separation(col):
    groups = [g[col].values for _, g in df.groupby("cultivar")]
    between = np.var([g.mean() for g in groups])
    within = np.mean([g.var() for g in groups])
    return between / within


sep = pd.Series({c: separation(c) for c in features}).sort_values(ascending=False)
top3 = list(sep.index[:3])
log("\nMeasurements that separate the cultivars best on their own:")
log(sep.round(2).head(5).to_string())

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, col in zip(axes, top3):
    sns.boxplot(data=df, x="cultivar", y=col, hue="cultivar", ax=ax, legend=False)
    ax.set_title(col)
    ax.set_xlabel("")
plt.suptitle("The three measurements that best tell the cultivars apart", y=1.02)
plt.tight_layout()
plt.savefig(FIG / "02_top_features_by_cultivar.png", dpi=150, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------- 3. Model it
X, y = df[features], df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
)

models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
log("\nModel comparison (5-fold cross-validation on the training set):")
cv_scores = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv)
    cv_scores[name] = scores
    log(f"  {name}: {scores.mean():.3f} (+/- {scores.std():.3f})")

best_name = max(cv_scores, key=lambda n: cv_scores[n].mean())
best = models[best_name].fit(X_train, y_train)
pred = best.predict(X_test)
log(f"\nBest model by cross-validation: {best_name}")
log(f"Accuracy on the held-out test set: {accuracy_score(y_test, pred):.3f}")
log("\n" + classification_report(y_test, pred, target_names=["Cultivar 1", "Cultivar 2", "Cultivar 3"]))

ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["Cultivar 1", "Cultivar 2", "Cultivar 3"], cmap="Blues"
)
plt.title(f"{best_name}: test-set predictions")
plt.tight_layout()
plt.savefig(FIG / "03_confusion_matrix.png", dpi=150)
plt.close()

# ----------------------------------------- 4. What does the model rely on?
forest = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE).fit(X_train, y_train)
importance = pd.Series(forest.feature_importances_, index=features).sort_values()
log("\nMost important measurements in the random forest:")
log(importance.sort_values(ascending=False).round(3).head(5).to_string())

plt.figure(figsize=(8, 6))
importance.plot.barh(color="#3b6ea5")
plt.title("What the random forest relies on most")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(FIG / "04_feature_importance.png", dpi=150)
plt.close()

(OUT / "results.txt").write_text("\n".join(lines), encoding="utf-8")
print("\nSaved figures to", FIG)
