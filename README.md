# SMS Spam Classifier

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/temurxon-abulqosimov/ai-ml/blob/main/notebooks/spam_classifier.ipynb)

Classifies SMS messages as **spam** or **ham** using TF-IDF features and three
linear models: Multinomial Naive Bayes, Logistic Regression and a linear SVM.

## Dataset

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
(Almeida & Hidalgo, UCI), stored at `data/spam.tsv`: 5,574 messages, of which
747 (13.4%) are spam. The file is tab-separated (`label<TAB>text`) and is read
with quoting disabled, because some messages contain stray `"` characters
that would otherwise merge rows.

## Workflow

1. **Split 80/20** with stratification, so both sets keep the 13.4% spam ratio.
   The 20% test set is set aside and used once, at the very end.
2. **Stratified 5-fold cross-validation on the 80% only.** Each model is scored
   on 5 folds and reported as mean ± std. With only ~600 training spam
   messages, a single split can give a lucky or unlucky score; averaging over
   folds gives a more reliable comparison.
3. **Tune with `GridSearchCV`** on the same folds (Naive Bayes `alpha`,
   LR/SVM `C`, TF-IDF `ngram_range`), selecting on F1.
4. **Refit the best model on the full 80%** and **evaluate once on the test set**.
5. **Deploy:** the fitted pipeline is saved to `models/spam_classifier.joblib`
   and used by `src/predict.py`.

### Avoiding data leakage

`TfidfVectorizer` sits *inside* the `Pipeline` together with the classifier.
During cross-validation, scikit-learn therefore refits the vectorizer on the
training folds of every split. If TF-IDF were fit on all the data before
cross-validation, the vocabulary and document frequencies of the validation
fold would leak into training and inflate the scores. For the same reason the
test set plays no part in fitting, tuning or model selection.

## Results

Stratified 5-fold CV on the training set, default settings:

| Model               | Accuracy      | Precision     | Recall        | F1            |
|---------------------|---------------|---------------|---------------|---------------|
| Naive Bayes         | 0.954 ± 0.005 | 1.000 ± 0.000 | 0.656 ± 0.034 | 0.791 ± 0.025 |
| Logistic Regression | 0.967 ± 0.003 | 0.990 ± 0.016 | 0.761 ± 0.023 | 0.860 ± 0.013 |
| Linear SVM          | 0.985 ± 0.003 | 0.982 ± 0.014 | 0.905 ± 0.009 | 0.942 ± 0.010 |

After tuning with GridSearchCV (same folds):

| Model               | CV F1         | Best parameters                  |
|---------------------|---------------|----------------------------------|
| Naive Bayes         | 0.953 ± 0.010 | `alpha=0.05`, `ngram_range=(1,2)` |
| Logistic Regression | 0.944 ± 0.010 | `C=100`, `ngram_range=(1,2)`      |
| Linear SVM          | 0.954 ± 0.008 | `C=5`, `ngram_range=(1,2)`        |

Tuning matters most for Naive Bayes and Logistic Regression. With default
settings they are very precise but miss many spam messages. After tuning, all
three models are within about one standard deviation of each other. The
linear SVM is selected because it has the highest mean CV F1.

**Held-out test set** (1,115 messages, used once), linear SVM:

| Accuracy | Precision (spam) | Recall (spam) | F1 (spam) |
|----------|------------------|---------------|-----------|
| 0.988    | 0.979            | 0.933         | 0.955     |

Confusion matrix: 963 true ham, 3 ham flagged as spam, 10 spam missed,
139 spam caught. The test F1 (0.955) agrees with the CV estimate
(0.954 ± 0.008), which suggests the CV procedure did not overfit.

Full numbers are written to `models/results.json`.

## Run in Google Colab

Open `notebooks/spam_classifier.ipynb` in Colab and choose **Runtime → Run all**. The notebook is
self-contained: it downloads the dataset, runs the whole workflow, plots the confusion matrix and
downloads `spam_classifier.joblib` and `results.json` to your computer. No GPU is needed.

The repository is private, so Colab asks you to authorize GitHub the first time
(tick **Include private repos**). Alternatively use **File → Upload notebook** in Colab.

## Run locally

```bash
pip install -r requirements.txt
python src/train.py                       # CV, tuning, test evaluation, saves model
python src/predict.py "WINNER!! Claim your free prize now" "See you at 6?"
echo "ok see u later" | python src/predict.py
```

All randomness uses `random_state=42`, so results are reproducible.
