# Wine Chemistry Analysis

**Question:** can the chemical makeup of a wine tell us which grape cultivar it came from?

**Why this project:** I studied Chemistry (BSc Hons, St. Stephen's College), so I wanted a first project where I could read the chemistry as well as the code. Phenols, flavanoids and proline are compounds I can reason about, not just column names.

## Data
The UCI Wine dataset: 178 wines from three cultivars grown in the same region of Italy, each with 13 chemical measurements. It ships with scikit-learn, so there is nothing to download. There are no missing values.

## What I did
1. **Explored** how each measurement differs between cultivars and how the measurements relate to each other.
2. **Ranked** single measurements by how well they separate the cultivars on their own.
3. **Compared** two models (logistic regression and a random forest) with 5-fold cross-validation on the training data, then tested the better one once on a held-out 25% of the wines.
4. **Looked inside** the random forest to see which measurements it relies on.

## What I found
- **Flavanoids, OD280/OD315 and proline** separate the cultivars best individually. Cultivar 3 has very low flavanoids (about 0.8, against about 3.0 for Cultivar 1), and Cultivar 1 has far more proline (about 1116, against roughly 520 to 630 for the others).
- **Color intensity and alcohol** also matter once the model combines features: Cultivar 2 is paler and lower in alcohol, Cultivar 3 is the darkest.
- Both models do well. In the main analysis, cross-validation gave logistic regression 97.7% and random forest 98.5%, and the random forest scored 100% on the 45 held-out test wines.

## How I checked it (`checks.py`)
The first numbers come from one split, so I tested whether they hold up.
- **Repeated cross-validation** (5 folds x 10 repeats, all 178 wines): logistic regression 98.3%, random forest 97.9%. The two models are effectively tied. The small gap in the main analysis was noise, so I do not claim either is better.
- **Label-shuffle test:** with the cultivar labels shuffled, accuracy fell to about 35% (best of 100 shuffles: 44%), against 98.3% with real labels. The model is finding real chemical signal, not memorising noise.

## Limits (read this before trusting the numbers)
- This is a small, clean, well-known dataset, so near-perfect scores are expected and say little about real-world wine classification.
- 45 test wines is a small test set; one or two different wines would move the score by several points. The repeated cross-validation figures are the steadier guide.
- It shows the three cultivars are chemically distinguishable here. It does not show why.

## Run it
Open [`wine-chemistry-analysis.ipynb`](wine-chemistry-analysis.ipynb) in Jupyter and run all cells, or run the scripts:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python analysis.py
```
Charts are saved to `figures/` and a text summary to `results.txt`.

## Files
- [`wine-chemistry-analysis.ipynb`](wine-chemistry-analysis.ipynb): the whole analysis and checks as a Jupyter notebook, with explanations and charts
- `analysis.py`: the whole analysis, with comments
- `checks.py`: repeated cross-validation and a label-shuffle test, output in `checks.txt`
- `figures/`: correlation heatmap, best separating measurements, confusion matrix, feature importance
- `results.txt`: printed output of the last run

## Tools
Python, pandas, NumPy, matplotlib, seaborn, scikit-learn
