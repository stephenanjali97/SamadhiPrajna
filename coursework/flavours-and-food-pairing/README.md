# Flavours and Food Pairing

> *Given the list of ingredients in a recipe, can we predict which cuisine it comes from?*

> **Coursework:** based on a lab from the IBM Data Science Professional Certificate (Coursera), using the course's recipes dataset. It is kept here as learning notes, not as an original project.

A multi-class classification exercise using a decision tree to tell Korean, Japanese, Chinese, Thai and Indian recipes apart from their ingredients alone.

**Notebook:** [`flavours-and-food-pairing.ipynb`](flavours-and-food-pairing.ipynb)

## Data

About 57,000 recipes, each labelled with a cuisine (or country) and a Yes/No flag for each of roughly 380 ingredients. It comes from IBM's *Data Science Methodology* course and was originally compiled for Ahn et al., ["Flavor network and the principles of food pairing"](https://www.nature.com/articles/srep00196), *Scientific Reports* (2011).

## Approach

1. **Cleaning:** harmonise cuisine names (for example `italy` becomes `italian`), drop cuisines with 50 recipes or fewer, encode ingredients as 0/1.
2. **Exploration:** the most common ingredients overall and the signature ingredients of each cuisine.
3. **Interpretable model:** a depth-3 decision tree to see which ingredients best separate the five cuisines.
4. **Evaluation:** hold out 30 recipes per cuisine as a balanced test set, train a deeper tree on the rest, and report accuracy, a classification report, a normalised confusion matrix and feature importances.

## Findings

- **Cumin** is the most discriminating ingredient (the tree's first split). Recipes with cumin are overwhelmingly Indian, with some Thai.
- **Roasted sesame seed** points strongly to Korean cuisine. Fish, soy sauce, starch, cilantro and yogurt also appear near the top of the tree.
- The tree predicts the cuisine far better than random guessing (20%), but it overfits, and the imbalanced training data (Korean recipes far outnumber Thai and Japanese) skews its predictions.

Next steps (tuning tree depth with cross-validation, class weighting, random forests and gradient boosting) are listed at the end of the notebook.

## Running it

```bash
pip install -r requirements.txt
jupyter lab flavours-and-food-pairing.ipynb
```

The first run downloads the dataset (about 30 seconds) and caches it in `data/recipes.csv`, which is git-ignored.

> **Note:** the committed notebook has no saved outputs. Run it once and commit it to show the charts on GitHub.
