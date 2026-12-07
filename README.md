# SamadhiPrajna

Personal machine learning projects for fun and learning. Each project lives in its own folder with its own README and requirements.

| Project | Question | Highlights |
|---|---|---|
| [Heart Disease Classification](heart-disease-classification/) | Given clinical measurements, can we predict whether a patient has heart disease? | EDA, model comparison, hyperparameter tuning, ROC/AUC and cross-validated metrics; a tuned Logistic Regression reaches 88.5% test accuracy |
| [Flavours and Food Pairing](flavours-and-food-pairing/) | Can the ingredients in a recipe predict which cuisine it comes from? | Data cleaning, flavour profiles per cuisine, an interpretable decision tree and its confusion matrix |

## Getting started

Requires Python 3.10+. From inside a project folder:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```
