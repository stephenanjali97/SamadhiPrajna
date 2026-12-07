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
4. **First model:** hold out 30 recipes per cuisine as a balanced test set and train a depth-15 decision tree on the rest.
5. **Improvement:** compare a baseline, the tree, a tuned tree, a class-balanced random forest and a class-balanced logistic regression with 5-fold cross-validation on the training recipes (scored by macro F1, which weighs every cuisine equally), confirm the top two with repeated cross-validation, then test the chosen model once on the held-out recipes.
6. **Interpretation:** read the logistic regression coefficients to find each cuisine's signature ingredients.

## Findings

| Model | Cross-validated macro F1 | Test accuracy |
| --- | --- | --- |
| Guess the most common cuisine | 0.10 | |
| Decision tree, depth 15 | 0.65 | 60% |
| Decision tree, tuned | 0.67 | |
| Random forest, class-balanced | 0.78 | |
| **Logistic regression, class-balanced** | **0.78** | **76%** |

- **Better model:** the depth-15 tree overfit (86% on its training data, 60% on the test set) and over-predicted Korean, the largest cuisine. Tuning the tree barely helped. A class-balanced random forest or logistic regression lifted macro F1 from about 0.65 to 0.78, and the two are effectively tied. The logistic regression reached 76% on the held-out test recipes.
- **Signature ingredients:** cumin, yogurt, cardamom and turmeric point to Indian; lemongrass, coconut and peanut to Thai; seaweed, sake and green tea to Japanese; roasted and black sesame seed to Korean; star anise and peanut oil to Chinese. Cumin is also the first split of the depth-3 tree.
- **Hardest cases:** Indian is the easiest to recognise (28 of 30 test recipes correct) and Japanese the hardest (16 of 30). The most common mix-up is between Chinese and Japanese.

**Limits:** ingredients are only present or absent, with no quantities or cooking methods; cuisine sizes are uneven; and a test set of 30 recipes per cuisine is small, so the cross-validated figures are the steadier guide.

## Running it

```bash
pip install -r requirements.txt
jupyter lab flavours-and-food-pairing.ipynb
```

The first run downloads the dataset (about 30 seconds) and caches it in `data/recipes.csv`, which is git-ignored.

