# Heart Disease Classification

> *Given clinical parameters about a patient, can we predict whether or not they have heart disease?*

> **Coursework:** this notebook follows Daniel Bourke's [Zero to Mastery ML](https://github.com/mrdbourke/zero-to-mastery-ml) course. The notebook text is the course author's. It is kept here as learning notes, not as an original project.

An end-to-end binary classification walkthrough, following a six-step machine learning framework: problem definition, data, evaluation, features, modelling and experimentation.

**Notebook:** [`end-to-end-heart-disease-classification.ipynb`](end-to-end-heart-disease-classification.ipynb)

## Data

303 patients from the [UCI Cleveland heart disease database](https://archive.ics.uci.edu/dataset/45/heart+disease), with 13 clinical features and a binary `target` (1 = heart disease present). Downloaded in [this formatted version](https://www.kaggle.com/datasets/sumaiyatasmeem/heart-disease-classification-dataset) from Kaggle.

| Feature | Description |
|---|---|
| `age`, `sex` | Age in years; 1 = male, 0 = female |
| `cp` | Chest pain type (0–3) |
| `trestbps`, `chol`, `fbs` | Resting blood pressure, serum cholesterol, fasting blood sugar > 120 mg/dl |
| `restecg`, `thalach`, `exang` | Resting ECG result, maximum heart rate achieved, exercise-induced angina |
| `oldpeak`, `slope` | ST depression induced by exercise and the slope of the peak exercise ST segment |
| `ca`, `thal` | Number of major vessels coloured by fluoroscopy; thalium stress test result |

The full data dictionary is in the notebook.

## Approach

1. **Exploratory data analysis:** class balance, crosstabs against the target, scatter plots, a correlation heatmap.
2. **Baselines:** always predicting "disease" is right about 54% of the time; predicting from sex alone is about 61%.
3. **Model comparison:** K-Nearest Neighbours, Logistic Regression and Random Forest.
4. **Hyperparameter tuning:** KNN tuned by hand, then `RandomizedSearchCV` and `GridSearchCV`.
5. **Evaluation beyond accuracy:** ROC curve and AUC, confusion matrix, classification report, 5-fold cross-validated precision, recall and F1.
6. **Feature importance:** Logistic Regression coefficients.

## Results

| Model | Test accuracy |
|---|---|
| KNN (default) | 68.9% |
| KNN (best `n_neighbors`) | 75.4% |
| Random Forest (tuned) | 86.9% |
| **Logistic Regression (tuned)** | **88.5%** |

Cross-validated metrics for the tuned Logistic Regression:

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.85 | 0.82 | 0.93 | 0.87 |

The project's 95% accuracy target was **not** reached. Ideas for closing the gap (more data, gradient boosting models, feature scaling and engineering) are at the end of the notebook.

## Running it

```bash
pip install -r requirements.txt
jupyter lab end-to-end-heart-disease-classification.ipynb
```

The dataset downloads automatically.

## Credits

Based on Daniel Bourke's [Zero to Mastery ML](https://github.com/mrdbourke/zero-to-mastery-ml) course.
