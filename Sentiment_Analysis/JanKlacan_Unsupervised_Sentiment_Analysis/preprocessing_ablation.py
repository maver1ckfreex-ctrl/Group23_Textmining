"""Measure the effect of individual preprocessing rules on sentiment predictions."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import nltk
import numpy as np
from gensim.models import KeyedVectors

from data_preparation import REMOTE_SOURCES, normalized, prepare_corpus
from sentiment_analysis import (
    BOUNDARIES, NEGATORS, NEGATION_WINDOW, Polarity, PolarityClusters,
    Word2VecSentiment, evaluate, load_embeddings, load_test_items,
)


class AblationScorer(Word2VecSentiment):
    """Use the original scoring rules with one selected rule disabled."""

    def __init__(self, embeddings: KeyedVectors, disabled: str) -> None:
        """Set up the original seed vectors and select a rule to disable."""
        super().__init__(embeddings, 0.06)
        self.disabled = disabled

    def score_tagged(self, tokens: Iterable[tuple[str, str]]) -> Polarity:
        """Calculate an average polarity while omitting the selected rule."""
        word_scores = []
        negation_end = -1
        for position, (token, tag) in enumerate(tokens):
            word = token.casefold()
            if word in BOUNDARIES:
                negation_end = -1
                continue
            if word in NEGATORS:
                if self.disabled != "negation":
                    negation_end = position + NEGATION_WINDOW
                continue
            if self.disabled != "pos_filter" and not tag.startswith(("JJ", "RB", "VB")):
                continue
            lookup = token if self.disabled == "casefold" else word
            if lookup not in self.embeddings:
                continue
            score = self.word_score(lookup)
            if self.disabled != "score_threshold" and abs(score) < self.word_score_threshold:
                continue
            if position <= negation_end:
                score = -score
                token = f"negated {token}"
            word_scores.append((token, score))
        value = float(np.mean([score for _, score in word_scores])) if word_scores else None
        return Polarity(value, tuple(word_scores))


def main() -> None:
    """Fit each configuration on the same training text and compare test metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--remote-cache", type=Path, required=True)
    parser.add_argument("--test-set", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    training, development, corpus = prepare_corpus(
        args.remote_cache, 2000, 42, REMOTE_SOURCES
    )
    embeddings = load_embeddings(args.embeddings, 400_000)
    if len(embeddings) != 400_000:
        raise ValueError("The experiment requires the first 400,000 Google News vectors.")
    items = load_test_items(args.test_set)
    training_and_development_text = {normalized(s.text) for s in training + development}
    if any(normalized(item.text) in training_and_development_text for item in items):
        raise ValueError("Training or development text overlaps with the test set.")
    training_tags = nltk.pos_tag_sents([nltk.word_tokenize(s.text, preserve_line=True) for s in training])
    test_tags = nltk.pos_tag_sents([nltk.word_tokenize(s.text, preserve_line=True) for s in items])

    results = {}
    for disabled in ("none", "casefold", "pos_filter", "score_threshold", "negation"):
        scorer = Word2VecSentiment(embeddings, 0.06) if disabled == "none" else AblationScorer(embeddings, disabled)
        train_scores = [scorer.score_tagged(tags) for tags in training_tags]
        clusters = PolarityClusters(train_scores, 42)
        test_scores = [scorer.score_tagged(tags) for tags in test_tags]
        predictions = [clusters.predict(score) for score in test_scores]
        metrics = evaluate(items, predictions)
        results[disabled] = {
            "training_scored": sum(score.value is not None for score in train_scores),
            "test_scored": sum(score.value is not None for score in test_scores),
            "test_word_scores": sum(len(score.word_scores) for score in test_scores),
            "centers": clusters.cluster_average_scores.tolist(),
            "thresholds": clusters.thresholds.tolist(),
            "metrics": metrics,
        }
        print(f"Disabled {disabled}: accuracy={metrics['accuracy']:.4f}, macro F1={metrics['macro_f1']:.4f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"corpus": corpus, "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
