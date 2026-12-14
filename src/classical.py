"""TF-IDF + Naive Bayes, Linear SVM and Random Forest (MVP-2, issue #6)."""
from __future__ import annotations

import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def build_models(seed: int) -> dict[str, Pipeline]:
    """Library defaults on purpose: v1 compares untuned baselines (tuning is v2, MVP-9)."""
    return {
        "Naive Bayes": Pipeline([("tfidf", TfidfVectorizer()), ("clf", MultinomialNB())]),
        "Linear SVM": Pipeline([("tfidf", TfidfVectorizer()), ("clf", LinearSVC(random_state=seed))]),
        "Random Forest": Pipeline([("tfidf", TfidfVectorizer()),
                                   ("clf", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1))]),
    }


def train(model: Pipeline, texts, labels) -> float:
    """Fit the model and return the training time in seconds."""
    start = time.perf_counter()
    model.fit(list(texts), list(labels))
    return time.perf_counter() - start
