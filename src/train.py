"""Train and evaluate SMS spam classifiers.

Workflow
--------
1. Stratified 80/20 train/test split. The test set is not touched until step 4.
2. Stratified 5-fold cross-validation on the training set only, comparing
   Naive Bayes, Logistic Regression and a linear SVM (reported as mean ± std).
3. GridSearchCV (same folds) tunes each model; the best one by CV F1 is chosen.
4. The chosen model is refit on the full 80% and scored once on the test set.
5. The fitted pipeline is saved for deployment (see predict.py).

TF-IDF lives inside the Pipeline, so in every fold the vectorizer is fit on
the training folds only. Fitting it on all data first would leak vocabulary
and document-frequency statistics from the validation fold into training.
"""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
METRICS = ["accuracy", "precision", "recall", "f1"]
# zero_division=0: a weak grid setting can predict no spam in a fold, which
# leaves precision undefined; count it as 0 instead of warning.
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
}


def load_data(path):
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"],
                     quoting=csv.QUOTE_NONE)  # messages contain stray quote marks
    y = (df["label"] == "spam").astype(int).to_numpy()  # spam = 1 (positive class)
    return df["text"].to_numpy(), y


def make_models():
    """Each entry: (pipeline, hyperparameter grid for GridSearchCV)."""
    ngrams = [(1, 1), (1, 2)]
    return {
        "naive_bayes": (
            Pipeline([("tfidf", TfidfVectorizer()), ("clf", MultinomialNB())]),
            {"tfidf__ngram_range": ngrams, "clf__alpha": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]},
        ),
        "logistic_regression": (
            Pipeline([
                ("tfidf", TfidfVectorizer()),
                ("clf", LogisticRegression(max_iter=2000, random_state=SEED)),
            ]),
            {"tfidf__ngram_range": ngrams, "clf__C": [1, 10, 100, 1000]},
        ),
        "linear_svm": (
            Pipeline([("tfidf", TfidfVectorizer()), ("clf", LinearSVC(random_state=SEED))]),
            {"tfidf__ngram_range": ngrams, "clf__C": [0.1, 1, 5, 10, 50]},
        ),
    }


def fmt(mean, std):
    return f"{mean:.3f} ± {std:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=ROOT / "data" / "spam.tsv", type=Path)
    parser.add_argument("--out", default=ROOT / "models", type=Path)
    args = parser.parse_args()

    X, y = load_data(args.data)
    print(f"Loaded {len(y)} messages, {y.sum()} spam ({y.mean():.1%})")

    # 1. Hold out 20% as the final test set.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Train: {len(y_train)} ({y_train.mean():.1%} spam) | "
          f"Test: {len(y_test)} ({y_test.mean():.1%} spam)\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {"baseline_cv": {}, "tuned_cv": {}}

    # 2. Baseline comparison with default hyperparameters.
    print("Stratified 5-fold CV on the training set (default settings)")
    print(f"{'model':<22}" + "".join(f"{m:>18}" for m in METRICS))
    for name, (pipe, _) in make_models().items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)
        row = {m: (scores[f"test_{m}"].mean(), scores[f"test_{m}"].std()) for m in METRICS}
        results["baseline_cv"][name] = {m: {"mean": a, "std": b} for m, (a, b) in row.items()}
        print(f"{name:<22}" + "".join(f"{fmt(*row[m]):>18}" for m in METRICS))

    # 3. Tune each model with the same folds, selecting on F1.
    print("\nGridSearchCV (same folds, refit on F1)")
    searches = {}
    for name, (pipe, grid) in make_models().items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring=SCORING, refit="f1", n_jobs=-1)
        gs.fit(X_train, y_train)
        i = gs.best_index_
        row = {m: (gs.cv_results_[f"mean_test_{m}"][i], gs.cv_results_[f"std_test_{m}"][i])
               for m in METRICS}
        results["tuned_cv"][name] = {
            "best_params": {k: list(v) if isinstance(v, tuple) else v
                            for k, v in gs.best_params_.items()},
            **{m: {"mean": a, "std": b} for m, (a, b) in row.items()},
        }
        searches[name] = gs
        print(f"{name:<22} F1 = {fmt(*row['f1'])}  params = {gs.best_params_}")

    best_name = max(searches, key=lambda n: searches[n].best_score_)
    best = searches[best_name].best_estimator_  # already refit on the full 80%
    print(f"\nSelected model: {best_name}")

    # 4. Evaluate once on the untouched test set.
    y_pred = best.predict(X_test)
    test = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    results["selected_model"] = best_name
    results["test"] = test
    print("\nHeld-out test set (used once)")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"], digits=3))
    tn, fp, fn, tp = np.ravel(test["confusion_matrix"])
    print(f"Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")

    # 5. Save the fitted pipeline and the results.
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, args.out / "spam_classifier.joblib")
    (args.out / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"\nSaved model and results to {args.out}/")


if __name__ == "__main__":
    main()
