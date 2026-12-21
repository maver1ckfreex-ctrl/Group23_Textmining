# Unsupervised sentiment analysis

This component classifies individual utterances about books, movies and restaurants as negative, neutral or positive using pretrained Word2Vec embeddings and K-means clustering. Sentence-level sentiment annotations are reserved for evaluation. Six manually selected reference words establish the sentiment orientation of the word embeddings.

## Source code

- [`data_preparation.py`](data_preparation.py) downloads the training text and prepares the training and development sets.
- [`sentiment_analysis.py`](sentiment_analysis.py) calculates polarity scores, learns the cluster boundaries and evaluates the model.
- [`preprocessing_ablation.py`](preprocessing_ablation.py) measures the effect of removing individual preprocessing rules.

## Data

The experiment uses the training splits of two English-language datasets from Hugging Face.

| Source | Available training entries | Training sentences used | Development sentences used |
| --- | ---: | ---: | ---: |
| [Sentiment-Analysis](https://huggingface.co/datasets/syedkhalid0/Sentiment-Analysis) | 83,989 | 2,000 | 490 |
| [Tweet Sentiment Extraction](https://huggingface.co/datasets/mteb/tweet_sentiment_extraction) | 26,732 | 2,000 | 500 |
| Total | 110,721 | 4,000 | 990 |

The dataset revisions are pinned in the code. We sample 1,800 text entries per source with seed 42 and a shuffle buffer of 4,096 entries. We extract only the text column, remove duplicate entries, split complete entries into 80% training and 20% development sets, segment sentences and remove duplicates across both sets. The training and development samples are capped at 2,000 and 500 sentences per source, respectively.

Evaluation uses the official `sentiment-topic-test-2026.tsv` containing 300 utterances. Supply the shared project test file when running the evaluation. The TSV must contain the columns `sentence id`, `text`, `sentiment` and `topic`.

## Methodology

1. Use NLTK tokenization and POS tagging to select adjectives, adverbs and verbs. Apply case folding when looking up word vectors.
2. Load the first 400,000 300-dimensional Google News Word2Vec embeddings. Average and normalize the embeddings of the positive reference words (*excellent, enjoyable, satisfying*) and negative reference words (*awful, disappointing, frustrating*) separately.
3. Calculate word polarity as `cos(w, P) - cos(w, N)`, where `P` and `N` are the positive and negative reference vectors. Skip words outside the embedding vocabulary and scores with absolute values below 0.06. Reverse polarity within a three-token negation window, ending at punctuation or contrast words.
4. Average the retained word scores to represent each utterance as a single polarity feature. Fit K-means on the training sentences with usable scores. Sort the three cluster centres and assign negative, neutral and positive labels in ascending order. The midpoints between neighbouring centres define classification thresholds. Utterances without a usable score receive the neutral label.

K-means uses three clusters, random seed 42, K-means++ initialization, 20 initializations, a maximum of 300 iterations, a tolerance of 0.0001 and the Lloyd algorithm.

## Reproduce the experiment

Use Python 3.12. Download the [Google News Word2Vec vectors](https://github.com/piskvorky/gensim-data/releases/tag/word2vec-google-news-300) and locate the official test file in the group repository.

From this directory, install the pinned dependencies and the NLTK resources.

```bash
python -m pip install nltk==3.10.4 numpy==2.5.5 gensim==4.4.0 scikit-learn==1.9.1 datasets==3.6.0 pyarrow==20.0.0
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng
```

Set the paths for your local files and experiment outputs.

```bash
export TM_VECTORS="/path/to/GoogleNews-vectors-negative300.bin.gz"
export TM_TEST_SET="/path/to/sentiment-topic-test-2026.tsv"
export TM_RUN_DIR="${TMPDIR:-/tmp}/tm-sentiment-run"
```

Run the full experiment. The first run downloads the pinned training samples. Later runs reuse the cached text.

```bash
python sentiment_analysis.py \
  --embeddings "$TM_VECTORS" \
  --fetch-remote --remote-cache "$TM_RUN_DIR/data" \
  --test-set "$TM_TEST_SET" --output-dir "$TM_RUN_DIR/results"
```

To inspect development examples before evaluation, use `--dev-only` and omit `--test-set`. The script accepts Word2Vec binary files, gzip-compressed binaries or a trusted Gensim KeyedVectors file containing the first 400,000 vectors.

After the full experiment, run the preprocessing comparison using the same cached data and embeddings.

```bash
python preprocessing_ablation.py \
  --embeddings "$TM_VECTORS" \
  --remote-cache "$TM_RUN_DIR/data" --test-set "$TM_TEST_SET" \
  --output "$TM_RUN_DIR/results/preprocessing_ablation.json"
```

Generated predictions and metrics are written to `TM_RUN_DIR`. The original experiment achieved 46.7% accuracy, 48.1% macro precision, 46.5% macro recall and 46.6% macro F1 on the official test data. Removing POS filtering reduced macro F1 to 35.89%.

## References

- [Mikolov et al. (2013), Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- [Turney (2002), Thumbs Up or Thumbs Down? Semantic Orientation Applied to Unsupervised Classification of Reviews](https://aclanthology.org/P02-1053/)
