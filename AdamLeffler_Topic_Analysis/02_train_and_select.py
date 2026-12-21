import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.base import clone

DATA_DIR = "data/processed"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42

train_df = pd.read_csv(os.path.join(DATA_DIR, "topic_train.tsv"), sep="\t")
val_df = pd.read_csv(os.path.join(DATA_DIR, "topic_val.tsv"), sep="\t")

X_train = train_df["text"].fillna("").astype(str)
y_train = train_df["topic"]
X_val = val_df["text"].fillna("").astype(str)
y_val = val_df["topic"]

print(f"Loaded {len(train_df)} train and {len(val_df)} val sentences.")

feature_configs = {
    "tfidf_uni": dict(ngram_range=(1, 1), min_df=2, sublinear_tf=True),
    "tfidf_uni_nostop": dict(
        ngram_range=(1, 1), min_df=2, sublinear_tf=True, stop_words="english"
    ),
    "tfidf_uni_bi": dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    "tfidf_uni_bi_nostop": dict(
        ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english"
    ),
}

# candidate classifiers
models = {
    "MultinomialNB (alpha=1.0)": MultinomialNB(alpha=1.0),
    "MultinomialNB (alpha=0.5)": MultinomialNB(alpha=0.5),
    "LogReg (alpha=10.0)": LogisticRegression(alpha=10.0, max_iter=1000, random_state=SEED),
    "LogReg (alpha=1.0)": LogisticRegression(alpha=1.0, max_iter=1000, random_state=SEED),
    "LogReg (alpha=0.2)": LogisticRegression(alpha=0.2, max_iter=1000, random_state=SEED),
    "LinearSVC (C=0.1)": LinearSVC(C=0.1, random_state=SEED),
    "LinearSVC (C=1.0)": LinearSVC(C=1.0, random_state=SEED),
    "LinearSVC (C=5.0)": LinearSVC(C=5.0, random_state=SEED),
}

results = []
best_score = -1.0
best_name = None
best_pipe = None

for feat_name, vec_params in feature_configs.items():
    for model_name, clf in models.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(**vec_params)),
            ("clf", clone(clf)),
        ])
        pipe.fit(X_train, y_train)
        val_preds = pipe.predict(X_val)

        acc = accuracy_score(y_val, val_preds)
        macro_f1 = f1_score(y_val, val_preds, average="macro")

        results.append({
            "features": feat_name,
            "model": model_name,
            "val_accuracy": round(acc, 4),
            "val_macro_f1": round(macro_f1, 4),
        })

        if macro_f1 > best_score:
            best_score = macro_f1
            best_name = f"{feat_name} + {model_name}"
            best_pipe = pipe

results_df = pd.DataFrame(results).sort_values("val_macro_f1", ascending=False)
results_path = os.path.join(OUT_DIR, "val_comparison.csv")
results_df.to_csv(results_path, index=False)

print("\nTop 10 validation runs:")
print(results_df.head(10).to_string(index=False))

print(f"\nSelected model: {best_name} (val Macro-F1 = {best_score:.4f})")
print("\nValidation classification report:")
print(classification_report(y_val, best_pipe.predict(X_val), digits=4))

# save winning pipeline for evaluation
model_path = os.path.join(OUT_DIR, "best_model.joblib")
joblib.dump(best_pipe, model_path)
print(f"Saved model -> {model_path}")
print(f"Saved comparison table -> {results_path}")

vec = best_pipe.named_steps["tfidf"]
clf = best_pipe.named_steps["clf"]
vocab = np.array(vec.get_feature_names_out())

print("\nTop 12 indicative features per topic:")
for i, topic in enumerate(clf.classes_):
    if hasattr(clf, "coef_"):
        scores = clf.coef_[i]
    else:
        scores = clf.feature_log_prob_[i] - clf.feature_log_prob_.mean(axis=0)
    top_idx = np.argsort(scores)[-12:][::-1]
    print(f"  {topic:10s}: {', '.join(vocab[top_idx])}")