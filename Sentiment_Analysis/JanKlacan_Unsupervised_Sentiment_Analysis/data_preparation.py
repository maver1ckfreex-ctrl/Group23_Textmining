"""Load review text and split it by complete review."""

# Import standard libraries
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

# Import third-party libraries
from datasets import load_dataset
from nltk.tokenize import sent_tokenize


# Pin the sources so sampling can be reproduced.
RemoteSources = dict[str, tuple[str, str]]
REMOTE_SOURCES: RemoteSources = {
    "sentiment": ("syedkhalid0/Sentiment-Analysis", "0227f47a0618b2a75361d3d261ff5756ecbcc868"),
    "tweets": ("mteb/tweet_sentiment_extraction", "7261898ee3b9a739595e8dbf41df6b2332f429bb"),
}
SourceMetadata = dict[str, str | int]
CorpusStats = dict[str, dict[str, int | SourceMetadata]]


@dataclass(frozen=True)
class Review:
    """Frozen data class representing a single review."""

    domain: str
    text: str


@dataclass(frozen=True)
class Sentence:
    """Frozen data class representing a single sentence."""

    domain: str
    text: str


def normalized(text: str) -> str:
    """Create a key for comparing text despite differences in case, punctuation, and spacing."""

    return re.sub(r"[^\w]+", " ", text.casefold()).strip()


def fetch_remote_reviews(cache_dir: Path, limit: int, seed: int, sources: RemoteSources) -> None:
    """Download and cache a text-only sample from each source's training split."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    for domain, (source, revision) in sources.items():
        path = cache_dir / f"{domain}.jsonl"
        metadata = {"dataset": source, "revision": revision, "seed": seed, "limit": limit}
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                if json.loads(stream.readline()) == metadata:
                    continue
            raise ValueError(f"{path} was sampled with different settings. Use a fresh cache directory.")
        dataset = load_dataset(source, split="train", revision=revision, streaming=True, token=False)
        shuffled = dataset.select_columns(["text"]).shuffle(seed=seed, buffer_size=4096)
        temporary = None
        try:
            with (
                NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_dir, delete=False) as out,
                closing(iter(shuffled)) as rows,
            ):
                temporary = Path(out.name)
                out.write(json.dumps(metadata) + "\n")
                texts = (row["text"].strip() for row in rows if isinstance(row["text"], str))
                for text in islice((text for text in texts if text), limit):
                    out.write(json.dumps(text, ensure_ascii=False) + "\n")
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        print(f"Cached {domain} training text in {path}", flush=True)


def verify_cached_reviews(
    cache_dir: Path, domain: str, expected_source: tuple[str, str]
) -> tuple[SourceMetadata, list[Review]]:
    """Read a domain's cached reviews and verify their dataset and revision."""

    path = cache_dir / f"{domain}.jsonl"
    with path.open(encoding="utf-8") as stream:
        metadata = json.loads(stream.readline())
        if (metadata.get("dataset"), metadata.get("revision")) != expected_source:
            raise ValueError(f"Unexpected data source in {path}")
        return metadata, [Review(domain, json.loads(line)) for line in stream]


def distinct_reviews_across_domains(reviews: Iterable[Review]) -> Iterator[Review]:
    """Keep the first copy of each nonempty review across all domains."""

    seen = set()
    for review in reviews:
        key = normalized(review.text)
        if key and key not in seen:
            seen.add(key)
            yield review


def review_sentences(reviews: Iterable[Review], seen: set[str]) -> list[Sentence]:
    """Extract unique nonempty sentences and add each new sentence key to the seen set."""

    sentences = []
    for review in reviews:
        for text in sent_tokenize(review.text.strip()):
            key = normalized(text)
            if key and key not in seen:
                seen.add(key)
                sentences.append(Sentence(review.domain, text))
    return sentences


def prepare_corpus(
    cache_dir: Path,
    sentences_per_domain: int,
    seed: int,
    remote_sources: RemoteSources,
) -> tuple[list[Sentence], list[Sentence], CorpusStats]:
    """Return training sentences, development sentences, and counts by domain.
    Split full reviews before taking sentences so that each review stays in one split.
    """

    reviews: list[Review] = []
    sources: dict[str, SourceMetadata] = {}
    for domain, source in remote_sources.items():
        metadata, cached_reviews = verify_cached_reviews(cache_dir, domain, source)
        sources[domain] = metadata
        reviews.extend(cached_reviews)
    input_counts = Counter(review.domain for review in reviews)
    grouped: dict[str, list[Review]] = {domain: [] for domain in sources}
    for review in distinct_reviews_across_domains(reviews):
        grouped[review.domain].append(review)

    # Split each domain's reviews into training and development splits. Keep all sentences from a review in the same split
    rng = random.Random(seed)
    splits = {}
    for domain, group in grouped.items():
        rng.shuffle(group)
        if len(group) < 2:
            raise ValueError(f"Need at least two distinct reviews for {domain}.")
        boundary = min(len(group) - 1, round(0.8 * len(group)))
        splits[domain] = (group[:boundary], group[boundary:])

    # Sample sentences from the training split of each domain and keep track of counts and seen sentences
    training: list[Sentence] = []
    development: list[Sentence] = []
    stats: CorpusStats = {}
    seen: set[str] = set()
    for domain, (training_reviews, development_reviews) in splits.items():
        candidates = review_sentences(training_reviews, seen)
        sample = rng.sample(candidates, min(sentences_per_domain, len(candidates)))
        training.extend(sample)
        stats[domain] = {
            "source": sources[domain],
            "input_reviews": input_counts[domain],
            "training_reviews": len(training_reviews),
            "development_reviews": len(development_reviews),
            "training_sentences": len(sample),
        }

    # Exclude exact repeats across splits and domains.
    for domain, (_, group) in splits.items():
        candidates = review_sentences(group, seen)
        sample = rng.sample(candidates, min(max(1, sentences_per_domain // 4), len(candidates)))
        development.extend(sample)
        stats[domain]["development_sentences"] = len(sample)
    return training, development, stats
