# SamadhiPrajna

Personal machine learning projects for fun and learning.

## Projects

| Notebook | Question | Techniques |
|---|---|---|
| [Flavours and Food Pairing](Flavours%20and%20Food%20Pairing.ipynb) | Can the ingredients in a recipe predict which cuisine it comes from? | Data cleaning with pandas, exploratory analysis, decision trees, stratified train/test split, confusion matrix, feature importance |
| [Heart Disease Classification](end-to-end-heart-disease-classification.ipynb) | Given clinical measurements, can we predict whether a patient has heart disease? | EDA, Logistic Regression / KNN / Random Forest, `RandomizedSearchCV` and `GridSearchCV` tuning, ROC/AUC, cross-validated precision, recall and F1, feature importance |

### Highlights

- **Heart disease:** a tuned Logistic Regression reaches **88.5% test accuracy** and **~85% 5-fold cross-validated accuracy** (recall 0.93, F1 0.87), against simple baselines of about 54–61%.
- **Flavours:** a single decision tree separates Korean, Japanese, Chinese, Thai and Indian recipes far better than chance (20%) from ingredient presence alone; cumin and roasted sesame seed are among the strongest signals.

## Running the notebooks

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Both notebooks download their datasets automatically. The recipes dataset is cached to `data/recipes.csv` after the first run (this folder is git-ignored).

## Credits

- The heart disease notebook is based on Daniel Bourke's [Zero to Mastery ML](https://github.com/mrdbourke/zero-to-mastery-ml) course; data from the [UCI Cleveland heart disease database](https://archive.ics.uci.edu/dataset/45/heart+disease).
- The recipes dataset comes from IBM's *Data Science Methodology* course, originally from Ahn et al., ["Flavor network and the principles of food pairing"](https://www.nature.com/articles/srep00196), *Scientific Reports* (2011).
