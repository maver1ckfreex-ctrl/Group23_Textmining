"""Train an unsupervised sentiment model and evaluate it on the test set."""

# Import standard libraries
import argparse
import csv
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

# Import third-party libraries
import nltk
import numpy as np
from gensim.models import KeyedVectors
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix

# Import local libraries
from data_preparation import (
    REMOTE_SOURCES,
    Sentence,
    fetch_remote_reviews,
    normalized,
    prepare_corpus,
)

LABELS = ("negative", "neutral", "positive")
POSITIVE_WORDS = ("excellent", "enjoyable", "satisfying")
NEGATIVE_WORDS = ("awful", "disappointing", "frustrating")
NEGATORS = {"not", "n't", "never", "no", "neither", "nor"}
# Keep the negation within its local clause and up to three subsequent tokens.
BOUNDARIES = {".", ",", ";", ":", "!", "?", "but", "yet", "however", "although"}
NEGATION_WINDOW = 3


@dataclass(frozen=True)
class Polarity:
    """Frozen data class representing a sentence's average polarity and the words that contributed to it."""

    value: float | None
    word_scores: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class TestItem:
    """Frozen data class representing an official test utterance with its ID, gold sentiment, and topic."""

    sentence_id: str
    text: str
    gold: str
    topic: str


class Metrics(TypedDict):
    """The scores and confusion matrix for one set of predictions."""

    macro_f1: float
    accuracy: float
    per_class: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]


class ModelMetrics(Metrics):
    """The overall scores for one model and its scores by topic."""

    by_topic: dict[str, Metrics]


def load_embeddings(path: Path, limit: int) -> KeyedVectors:
    """Open saved Gensim vectors or load up to specified number of words from a word2vec binary file."""
    if path.suffix == ".kv":
        return KeyedVectors.load(str(path), mmap="r")
    return KeyedVectors.load_word2vec_format(str(path), binary=True, limit=limit)


class Word2VecSentiment:
    """Calculate a polarity score for each utterance using word vectors."""

    def __init__(self, embeddings: KeyedVectors, word_score_threshold: float) -> None:
        """Use the positive and negative word vectors to set up cosine similarity scores."""
        self.embeddings = embeddings
        self.word_score_threshold = word_score_threshold
        self.direction = self.average_word_vector(POSITIVE_WORDS) - self.average_word_vector(NEGATIVE_WORDS)

    def average_word_vector(self, words: Sequence[str]) -> NDArray[np.floating]:
        """Average the normalized word vectors and normalize the resulting vector."""
        missing = [word for word in words if word not in self.embeddings]
        if missing:
            raise ValueError(f"These words are missing from the word embeddings: {', '.join(missing)}")
        vectors = [self.embeddings.get_vector(word, norm=True) for word in words]
        center = np.mean(vectors, axis=0)
        return center / np.linalg.norm(center)

    @lru_cache(maxsize=50_000)
    def word_score(self, word: str) -> float:
        """Return positive minus negative cosine similarity, or return zero for an unknown word."""
        if word not in self.embeddings:
            return 0.0
        vector = self.embeddings.get_vector(word, norm=True)
        return float(vector @ self.direction)

    def score_texts(self, texts: Iterable[str]) -> list[Polarity]:
        """Tokenize and tag each utterance, then return its polarity score and word scores."""
        tokens = [nltk.word_tokenize(text, preserve_line=True) for text in texts]
        tagged_sentences = nltk.pos_tag_sents(tokens, lang="eng")
        return [self.score_tagged(sentence) for sentence in tagged_sentences]

    def score_tagged(self, tokens: Iterable[tuple[str, str]]) -> Polarity:
        """Average adjective, adverb, and verb scores after applying the rules for negation.
        Rule: a sentence gets a polarity score if it has a word score at or above the threshold in absolute value.
        """
        word_scores = []
        negation_end = -1
        for position, (token, tag) in enumerate(tokens):
            word = token.casefold()
            if word in BOUNDARIES:
                negation_end = -1
                continue
            if word in NEGATORS:
                negation_end = position + NEGATION_WINDOW
                continue
            if not tag.startswith(("JJ", "RB", "VB")):
                continue
            score = self.word_score(word)
            if abs(score) < self.word_score_threshold:
                continue
            if position <= negation_end:
                score = -score
                token = f"negated {token}"
            word_scores.append((token, score))
        value = float(np.mean([score for _, score in word_scores])) if word_scores else None
        return Polarity(value, tuple(word_scores))


class PolarityClusters:
    """Group the training scores into three clusters and order them by polarity."""

    def __init__(self, training_scores: Iterable[Polarity], seed: int) -> None:
        """Use the training scores to find three clusters and set two polarity thresholds."""
        values = np.asarray([score.value for score in training_scores if score.value is not None])
        if len(np.unique(values)) < len(LABELS):
            raise ValueError("Clustering requires at least three different polarity scores in the training set.")
        model = KMeans(n_clusters=len(LABELS), random_state=seed, n_init=20).fit(values.reshape(-1, 1))
        self.cluster_average_scores = np.sort(model.cluster_centers_.ravel())
        self.thresholds = (self.cluster_average_scores[:-1] + self.cluster_average_scores[1:]) / 2

    def predict(self, score: Polarity) -> str:
        """Apply the polarity thresholds to predict a label. Predict neutral when there is no score."""
        if score.value is None:
            return "neutral"
        return LABELS[np.searchsorted(self.thresholds, score.value)]

    def development_results(
        self, sentences: Iterable[Sentence], scores: Iterable[Polarity], examples: int = 3
    ) -> dict[str, object]:
        """Count development set predictions by topic and show examples from each cluster."""
        candidates: dict[str, list[tuple[Sentence, float, tuple[tuple[str, float], ...]]]] = {
            label: [] for label in LABELS
        }
        neutral_without_score: Counter[str] = Counter()
        for sentence, score in zip(sentences, scores, strict=True):
            if score.value is None:
                neutral_without_score[sentence.domain] += 1
            else:
                candidates[self.predict(score)].append((sentence, score.value, score.word_scores))
        counts = {}
        representatives = {}
        for label, average in zip(LABELS, self.cluster_average_scores, strict=True):
            members = candidates[label]
            counts[label] = dict(Counter(sentence.domain for sentence, _, _ in members))
            nearest = sorted(members, key=lambda item: abs(item[1] - average))
            representatives[label] = [
                {"topic": sentence.domain, "text": sentence.text, "score": value, "word_scores": word_scores}
                for sentence, value, word_scores in nearest[:examples]
            ]
        return {
            "cluster_counts": counts,
            "neutral_without_score_by_topic": dict(neutral_without_score),
            "examples_by_cluster": representatives,
        }


def load_test_items(path: Path) -> list[TestItem]:
    """Read the official TSV into one record per utterance."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [
            TestItem(row["sentence id"], row["text"], row["sentiment"], row["topic"])
            for row in csv.DictReader(stream, delimiter="\t")
        ]


def measure(gold: Sequence[str], predictions: Sequence[str]) -> Metrics:
    """Calculate overall scores, per-label scores, and the confusion matrix."""
    scores = classification_report(gold, predictions, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "macro_f1": scores["macro avg"]["f1-score"],
        "accuracy": scores["accuracy"],
        "per_class": {label: scores[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(gold, predictions, labels=LABELS).tolist(),
    }


def evaluate(items: Sequence[TestItem], predictions: Sequence[str]) -> ModelMetrics:
    """Score the predictions against the gold labels overall and by topic."""
    gold = [item.gold for item in items]
    indices_by_topic: dict[str, list[int]] = {}
    for i, item in enumerate(items):
        indices_by_topic.setdefault(item.topic, []).append(i)
    by_topic = {}
    for topic, indices in sorted(indices_by_topic.items()):
        by_topic[topic] = measure([gold[i] for i in indices], [predictions[i] for i in indices])
    return {**measure(gold, predictions), "by_topic": by_topic}


def write_predictions(
    path: Path,
    items: Iterable[TestItem],
    scores: Iterable[Polarity],
    predictions: Iterable[str],
) -> None:
    """Write one TSV row per test item with the predictions and word scores."""
    columns = ["sentence id", "topic", "text", "gold", "word2vec_clustering", "polarity_score", "word_scores"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for item, score, prediction in zip(items, scores, predictions, strict=True):
            writer.writerow({
                "sentence id": item.sentence_id,
                "topic": item.topic,
                "text": item.text,
                "gold": item.gold,
                "word2vec_clustering": prediction,
                "polarity_score": None if score.value is None else round(score.value, 5),
                "word_scores": json.dumps([(word, round(value, 4)) for word, value in score.word_scores], ensure_ascii=False),
            })


def run(args: argparse.Namespace) -> None:
    """Train the model, check the development set, and optionally evaluate the test set."""
    if args.fetch_remote:
        fetch_remote_reviews(args.remote_cache, args.remote_review_limit, args.seed, REMOTE_SOURCES)
    training_set, development_set, corpus = prepare_corpus(
        args.remote_cache, args.sentences_per_domain, args.seed, REMOTE_SOURCES
    )

    embeddings = load_embeddings(args.embeddings, args.embedding_limit)
    scorer = Word2VecSentiment(embeddings, args.word_score_threshold)
    training_scores = scorer.score_texts([sentence.text for sentence in training_set])
    development_scores = scorer.score_texts([sentence.text for sentence in development_set])
    clusters = PolarityClusters(training_scores, args.seed)
    development_results = clusters.development_results(development_set, development_scores)
    if not clusters.thresholds[0] <= 0 <= clusters.thresholds[1]:
        print("Development set check: a score of zero falls outside the neutral cluster.")
    if not clusters.cluster_average_scores[0] < 0 < clusters.cluster_average_scores[-1]:
        print("Development set check: expected a negative average below zero and a positive average above zero.")
    print("Average polarity scores by cluster:", ", ".join(
        f"{score:.3f}" for score in clusters.cluster_average_scores
    ), flush=True)
    report: dict[str, object] = {
        "settings": {
            "training_datasets": "datasets_2",
            "seed": args.seed,
            "embedding_file": args.embeddings.name,
            "embedding_vocabulary": len(embeddings),
            "positive_words": POSITIVE_WORDS,
            "negative_words": NEGATIVE_WORDS,
            "word_score_threshold": args.word_score_threshold,
            "negation_window": NEGATION_WINDOW,
            "label_order": LABELS,
            "cluster_average_scores": clusters.cluster_average_scores.tolist(),
            "polarity_thresholds": clusters.thresholds.tolist(),
        },
        "corpus": corpus,
        "development_set": development_results,
    }
    if args.dev_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / "development.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved development set results to {path}")
        return

    # The official TSV enters only after every model setting and mapping is fixed.
    items = load_test_items(args.test_set)
    if not items or len({item.sentence_id for item in items}) != len(items) or any(item.gold not in LABELS for item in items):
        raise ValueError("The test set must have unique sentence IDs and known sentiment labels.")
    training_and_development_text = {normalized(sentence.text) for sentence in training_set + development_set}
    if any(normalized(item.text) in training_and_development_text for item in items):
        raise ValueError("A sentence from the training or development set also occurs in the test set. Evaluation stopped.")

    scores = scorer.score_texts([item.text for item in items])
    predictions = [clusters.predict(score) for score in scores]
    metrics = evaluate(items, predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(args.output_dir / "predictions.tsv", items, scores, predictions)
    report["test_neutral_without_score_by_topic"] = dict(Counter(
        item.topic for item, score in zip(items, scores, strict=True) if score.value is None
    ))
    report["test_results"] = {"word2vec_clustering": metrics}
    (args.output_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Word2vec clustering macro F1 {metrics['macro_f1']:.3f} | accuracy {metrics['accuracy']:.3f}")
    print(f"Saved predictions and metrics to {args.output_dir}")


def main() -> None:
    """Read and validate the command-line options, then run the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, required=True, help="Local Google News word2vec .bin/.bin.gz or trusted Gensim .kv")
    parser.add_argument("--embedding-limit", type=int, default=400_000, help="Maximum vocabulary size for word2vec binaries")
    parser.add_argument("--remote-cache", type=Path, required=True, help="Directory for cached training text")
    parser.add_argument("--fetch-remote", action="store_true", help="Stream the pinned public datasets into --remote-cache")
    parser.add_argument("--remote-review-limit", type=int, default=1800)
    parser.add_argument("--sentences-per-domain", type=int, default=2000, help="Maximum training sentences per source")
    parser.add_argument("--word-score-threshold", type=float, default=0.06, help="Ignore word scores below this absolute value")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-only", action="store_true", help="Inspect the development set without opening the test set")
    parser.add_argument("--test-set", type=Path, help="Path to the official sentiment-topic test TSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.dev_only and args.test_set is None:
        parser.error("--test-set is required for evaluation")
    if min(args.sentences_per_domain, args.remote_review_limit, args.embedding_limit) < 1:
        parser.error("Sampling and vocabulary limits must be positive")
    if not 0 < args.word_score_threshold <= 2:
        parser.error("--word-score-threshold must be between zero and two")
    run(args)


if __name__ == "__main__":
    main()
