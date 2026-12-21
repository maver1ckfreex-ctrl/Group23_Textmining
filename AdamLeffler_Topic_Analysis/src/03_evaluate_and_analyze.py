import html
import os
import re
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

MODEL_PATH = "outputs/best_model.joblib"
TEST_PATH = "data/official_test/sentiment-topic-test-2026.tsv"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

LABELS = ["book", "movie", "restaurant"]


# copied from 01_build_dataset.py
def clean_sentence(text):
    text = html.unescape(str(text))
    text = text.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.lower()
    text = re.sub(r"\s+([.,!?;:%\)\]])", r"\1", text)
    text = re.sub(r"([\(\[])\s+", r"\1", text)
    text = re.sub(r"\s+n\s*'\s*t\b", "n't", text)
    text = re.sub(r"\s+'\s*(s|re|ve|ll|d|m|t)\b", r"'\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def top_push_words(text, true_label, pred_label, vec, clf, vocab, classes, k=5):
    x = vec.transform([text])
    idx = x.indices
    vals = x.data
    i_true = classes.index(true_label)
    i_pred = classes.index(pred_label)

    if hasattr(clf, "feature_log_prob_"):
        diffs = vals * (
            clf.feature_log_prob_[i_pred, idx] - clf.feature_log_prob_[i_true, idx]
        )
    else:
        diffs = vals * (clf.coef_[i_pred, idx] - clf.coef_[i_true, idx])

    order = np.argsort(diffs)[::-1]
    push = [
        f"{vocab[idx[o]]} (+{diffs[o]:.3f})" for o in order if diffs[o] > 0
    ][:k]
    return ", ".join(push)


pipe = joblib.load(MODEL_PATH)
vec = pipe.named_steps["tfidf"]
clf = pipe.named_steps["clf"]
vocab = vec.get_feature_names_out()
classes = list(clf.classes_)

test_df = pd.read_csv(TEST_PATH, sep="\t")
test_df["clean_text"] = test_df["text"].apply(clean_sentence)

y_true = test_df["topic"]
y_pred = pipe.predict(test_df["clean_text"])

acc = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(y_true, y_pred, average="macro")
weighted_f1 = f1_score(y_true, y_pred, average="weighted")

print(f"Official test set size: {len(test_df)} utterances")
print(f"Accuracy    : {acc:.4f} ({int((y_true == y_pred).sum())}/{len(test_df)})")
print(f"Macro-F1    : {macro_f1:.4f}")
print(f"Weighted-F1 : {weighted_f1:.4f}")

print("\nOfficial test classification report:")
print(classification_report(y_true, y_pred, labels=LABELS, digits=4))

cm = confusion_matrix(y_true, y_pred, labels=LABELS)
cm_df = pd.DataFrame(
    cm,
    index=[f"true_{l}" for l in LABELS],
    columns=[f"pred_{l}" for l in LABELS],
)
print("Confusion matrix (counts):")
print(cm_df.to_string())

off_diag = []
for i, t in enumerate(LABELS):
    for j, p in enumerate(LABELS):
        if i != j:
            off_diag.append((cm[i, j], t, p))
off_diag.sort(reverse=True)
top_n, top_t, top_p = off_diag[0]
print(f"\nMost common confusion: true '{top_t}' -> predicted '{top_p}' ({top_n} cases)")

test_df["pred_topic"] = y_pred
test_df["correct"] = test_df["topic"] == test_df["pred_topic"]
if hasattr(clf, "predict_proba"):
    probs = pipe.predict_proba(test_df["clean_text"])
    test_df["pred_conf"] = probs.max(axis=1).round(4)

print("\nAccuracy by gold sentiment:")
sent_stats = test_df.groupby("sentiment")["correct"].agg(["count", "sum", "mean"])
sent_stats["accuracy"] = sent_stats["mean"].round(4)
print(sent_stats[["count", "sum", "accuracy"]].to_string())

# save full predictions and annotated error cases
pred_cols = ["sentence id", "text", "sentiment", "topic", "pred_topic", "correct"]
if "pred_conf" in test_df.columns:
    pred_cols.append("pred_conf")
preds_path = os.path.join(OUT_DIR, "test_predictions.tsv")
test_df[pred_cols].to_csv(preds_path, sep="\t", index=False)

errors = test_df[~test_df["correct"]].copy()
errors["top_push_words"] = [
    top_push_words(txt, t, p, vec, clf, vocab, classes)
    for txt, t, p in zip(errors["clean_text"], errors["topic"], errors["pred_topic"])
]
if "pred_conf" in errors.columns:
    errors = errors.sort_values("pred_conf", ascending=False)

err_cols = ["sentence id", "sentiment", "topic", "pred_topic"]
if "pred_conf" in errors.columns:
    err_cols.append("pred_conf")
err_cols += ["top_push_words", "text"]

err_path = os.path.join(OUT_DIR, "error_cases.tsv")
errors[err_cols].to_csv(err_path, sep="\t", index=False)

print(f"\nSaved predictions -> {preds_path}")
print(f"Saved {len(errors)} error cases -> {err_path}")

print("\nSample misclassified utterances (highest confidence first):")
for _, row in errors.head(8).iterrows():
    conf_str = f" conf={row['pred_conf']:.2f}" if "pred_conf" in row else ""
    print(
        f"  [id={row['sentence id']}] {row['topic']} -> {row['pred_topic']}"
        f" ({row['sentiment']}{conf_str})"
    )
    print(f"    text : {row['text']}")
    print(f"    words: {row['top_push_words']}")

# figure 4 - confuison matrix
row_pcts = cm / cm.sum(axis=1, keepdims=True) * 100
cmap = LinearSegmentedColormap.from_list(
    "poster_cm", ["#F3F5F7", "#8ECAC3", "#2A9D8F", "#4A2545"]
)

fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=300)
ax.imshow(row_pcts, cmap=cmap, vmin=0, vmax=100, aspect="auto")

for i in range(len(LABELS)):
    for j in range(len(LABELS)):
        txt_color = "white" if row_pcts[i, j] >= 48 else "#1F2933"
        ax.text(
            j,
            i,
            f"{cm[i, j]}\n({row_pcts[i, j]:.1f}%)",
            ha="center",
            va="center",
            color=txt_color,
            fontsize=10,
            fontweight="bold",
        )

ax.set_xticks(range(len(LABELS)))
ax.set_xticklabels([l.capitalize() for l in LABELS], fontsize=10)
ax.set_yticks(range(len(LABELS)))
ax.set_yticklabels([l.capitalize() for l in LABELS], fontsize=10)
ax.set_xlabel("Predicted topic", fontsize=10, labelpad=6, fontweight="bold")
ax.set_ylabel("True topic", fontsize=10, labelpad=6, fontweight="bold")
ax.set_title(
    f"Topic Confusion Matrix (Official Test Set, n = {len(test_df)})",
    fontsize=10.5,
    pad=10,
    fontweight="bold",
    color="#2B1B29",
)

for spine in ax.spines.values():
    spine.set_visible(False)
ax.tick_params(length=0)

fig_path = os.path.join(OUT_DIR, "figure4_confusion_matrix.png")
plt.tight_layout()
plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved Figure 4 -> {fig_path}")