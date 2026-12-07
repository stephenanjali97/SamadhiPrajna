# Predicting Diabetes Progression

**Question:** how much of a patient's disease progression after one year can be predicted from ten baseline measurements, and which measurements matter most?

## Data
The scikit-learn Diabetes dataset: 442 patients, ten baseline variables (age, sex, BMI, average blood pressure and six blood serum measurements, s1 to s6), and a score for disease progression one year later. The variables come already centred and scaled, which is why the values look unfamiliar. There are no missing values.

## What I did
1. **Explored** the target and checked how each variable correlates with it.
2. **Compared five approaches** with 5-fold cross-validation on the training set: a "guess the average" baseline, linear regression, ridge regression, a random forest and gradient boosting.
3. **Tested the best one once** on a held-out 25% of patients.
4. **Looked at the ridge coefficients** to see which variables push the prediction up or down.

## What I found
- **BMI, s5 and blood pressure** have the strongest links with progression (correlations of about 0.6, 0.6 and 0.4). Higher BMI and higher s5 go with faster progression, and higher s3 goes with slower progression.
- **The simple model won.** Linear regression (cross-validated R-squared about 0.46) beat the random forest and gradient boosting (about 0.38). With only 442 patients and mostly linear relationships, the more flexible models had little to gain and more to overfit.
- **On unseen patients** the linear model reached an R-squared of about 0.49 and was off by about 41 points on average, against about 66 points for always guessing the average.

## How I checked it (`checks.py`)
The 0.49 comes from one train/test split, so I tested whether it was a lucky one.
- **Repeated cross-validation** (5 folds x 10 repeats, all 442 patients): linear regression R-squared 0.48, random forest 0.44. The simple model still wins, though by a small margin.
- **50 different random splits:** the linear model's test R-squared averaged 0.47, and the middle 90% of splits fell between 0.39 and 0.54. So 0.49 was typical, and the honest summary is "about 0.45 to 0.5, with a spread of roughly 0.15 depending on the split".

## Limits
- An R-squared near 0.5 means roughly half the variation is explained. That is useful, but it is not accurate enough to make decisions about an individual patient.
- Several blood variables are strongly correlated with each other (for example s1 and s2), so their individual coefficients are unstable and can even take opposite signs. I would not read them as separate effects.
- The data is old, small and bundled for teaching. This is a practice project on modelling, not a medical finding.

## Run it
Open [`diabetes-progression-regression.ipynb`](diabetes-progression-regression.ipynb) in Jupyter and run all cells, or run the scripts:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python analysis.py
```
Charts are saved to `figures/` and a text summary to `results.txt`.

## Files
- [`diabetes-progression-regression.ipynb`](diabetes-progression-regression.ipynb): the whole analysis and checks as a Jupyter notebook, with explanations and charts
- `analysis.py`: the whole analysis, with comments
- `checks.py`: repeated cross-validation and 50 random splits, output in `checks.txt`
- `figures/`: target distribution, correlations, predicted vs actual, ridge coefficients
- `results.txt`: printed output of the last run

## Tools
Python, pandas, NumPy, matplotlib, seaborn, scikit-learn
