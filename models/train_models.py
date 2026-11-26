"""
Trains and compares multiple classical ML models for the emotion
classification task, then saves:

  models/vectorizer.joblib        -> fitted TF-IDF vectorizer
  models/best_model.joblib        -> best-performing model (by macro-F1)
  models/all_models/<name>.joblib -> every trained model, for the app's
                                      "compare models" tab
  models/leaderboard.json         -> metrics for every model
  models/confusion_matrices.json  -> confusion matrix per model (for plots)

Models compared (all trained on the same TF-IDF features so the
comparison is fair):
  - Logistic Regression
  - Linear SVM (LinearSVC)
  - Multinomial Naive Bayes
  - Random Forest

Run:
    python models/train_models.py
"""

import os
import sys
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from emotion_taxonomy import EMOTION_LABELS  # noqa: E402

HERE = os.path.dirname(__file__)
DATA_PATH = os.path.join(HERE, "..", "data", "processed_emotions.csv")
ALL_MODELS_DIR = os.path.join(HERE, "all_models")
RANDOM_STATE = 42


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["text", "emotion"])
    df = df[df["emotion"].isin(EMOTION_LABELS)]
    return df


def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def main():
    os.makedirs(ALL_MODELS_DIR, exist_ok=True)

    df = load_data()
    print(f"Loaded {len(df)} labeled rows across {df['emotion'].nunique()} emotions")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["emotion"],
        test_size=0.2, random_state=RANDOM_STATE, stratify=df["emotion"],
    )

    vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = build_models()
    leaderboard = {}
    confusion_matrices = {}
    labels_sorted = sorted(df["emotion"].unique())

    best_name, best_f1, best_model = None, -1.0, None

    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train_vec, y_train)
        train_time = time.time() - t0

        preds = model.predict(X_test_vec)
        acc = accuracy_score(y_test, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="macro", zero_division=0
        )
        report = classification_report(
            y_test, preds, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_test, preds, labels=labels_sorted).tolist()

        leaderboard[name] = {
            "accuracy": round(acc, 4),
            "macro_precision": round(precision, 4),
            "macro_recall": round(recall, 4),
            "macro_f1": round(f1, 4),
            "train_time_sec": round(train_time, 3),
            "per_class": {
                k: {kk: round(vv, 3) for kk, vv in v.items()}
                for k, v in report.items()
                if k in labels_sorted
            },
        }
        confusion_matrices[name] = {"labels": labels_sorted, "matrix": cm}

        joblib.dump(model, os.path.join(ALL_MODELS_DIR, f"{name.replace(' ', '_')}.joblib"))

        print(f"{name:20s} | acc={acc:.3f}  macro-F1={f1:.3f}  ({train_time:.2f}s)")

        if f1 > best_f1:
            best_name, best_f1, best_model = name, f1, model

    # Save vectorizer + best model
    joblib.dump(vectorizer, os.path.join(HERE, "vectorizer.joblib"))
    joblib.dump(best_model, os.path.join(HERE, "best_model.joblib"))

    with open(os.path.join(HERE, "leaderboard.json"), "w") as f:
        json.dump(
            {"leaderboard": leaderboard, "best_model": best_name, "labels": labels_sorted},
            f, indent=2,
        )
    with open(os.path.join(HERE, "confusion_matrices.json"), "w") as f:
        json.dump(confusion_matrices, f, indent=2)

    print(f"\nBest model by macro-F1: {best_name} ({best_f1:.3f})")
    print("Saved vectorizer, best_model, all_models/*, leaderboard.json, confusion_matrices.json")


if __name__ == "__main__":
    main()
