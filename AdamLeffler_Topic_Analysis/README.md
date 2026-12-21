# Topic Analysis (Group 23)

Supervised utterance-level topic classification (`book`, `movie`, `restaurant`) for Text Mining for AI. Part of Group 23's final project; this folder covers Adam Leffler's topic analysis component.

## Setup and reproduction

Tested on Python 3.12. Install dependencies from the project root:

```bash
pip install -r requirements.txt
```

Note that `02_train_and_select.py` uses `LogisticRegression(alpha=...)` instead of the deprecated `C` argument, so it requires `scikit-learn >= 1.10`.

Data files are not included in this archive. To reproduce the run, place the three raw samples (`movies_sample.tsv`, `yelp_sample.tsv`, `books_sample.tsv`, each with a `text` column) in `data/raw/` and the provided test file (`sentiment-topic-test-2026.tsv`) in `data/official_test/`. If you re-stream Yelp or Amazon Reviews from Hugging Face, set `HF_TOKEN` as an environment variable rather than putting it in code.

Run the scripts in order from the project root:

```bash
python src/01_build_dataset.py
python src/02_train_and_select.py
python src/03_evaluate_and_analyze.py
```

- `src/01_build_dataset.py`: filters Yelp reviews with dining keywords, sentence-splits multi-sentence reviews (`nltk.sent_tokenize`), strips HTML/URLs, lowercases, normalizes spaced punctuation and contractions, keeps unique sentences of 8 to 40 words, drops cross-topic duplicates, balances to 4,000 sentences per topic, and saves an 80/20 stratified split (`SEED = 42`) to `data/processed/topic_train.tsv` and `data/processed/topic_val.tsv`.
- `src/02_train_and_select.py`: tests 32 scikit-learn pipelines (unigrams vs. unigrams+bigrams, with/without English stopwords, across MultinomialNB, LogisticRegression, and LinearSVC) on `topic_val.tsv`. Saves all validation scores to `outputs/val_comparison.csv` and the best pipeline (by validation Macro-F1) to `outputs/best_model.joblib`.
- `src/03_evaluate_and_analyze.py`: evaluates `outputs/best_model.joblib` once on `data/official_test/sentiment-topic-test-2026.tsv` using the same `clean_sentence` preprocessing. Writes `outputs/test_predictions.tsv`, `outputs/error_cases.tsv` (with top log-likelihood features pushing each error toward the predicted class), and `outputs/figure4_confusion_matrix.png`.

## Data

- `movie`: Cornell `sentence polarity dataset v1.0` (10,662 snippets -> 9,470 unique sentences after cleaning; 4,000 sampled). Available at https://www.cs.cornell.edu/people/pabo/movie-review-data/ and in NLTK under `sentence_polarity`.
- `restaurant`: `Yelp/yelp_review_full` train split (first 5,000 rows -> 3,297 after dining-keyword filtering -> 25,221 unique sentences; 4,000 sampled). Available at https://huggingface.co/datasets/Yelp/yelp_review_full.
- `book`: `McAuley-Lab/Amazon-Reviews-2023` Books reviews (first 5,000 rows -> 34,599 unique sentences; 4,000 sampled). Available at https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023.

The final balanced corpus has 12,000 sentences (9,600 train, 2,400 validation; 3,200 train / 800 validation per topic). The official VU test set has 300 utterances (`book`: 98, `movie`: 100, `restaurant`: 102) and is not touched during training or model selection.

## Results

Best model on validation: `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` with stopwords kept + `MultinomialNB(alpha=0.5)`.

- Validation (`n = 2,400`): accuracy 0.8925, Macro-F1 0.8918
- Official test (`n = 300`): accuracy 0.8367 (251/300), Macro-F1 0.8341, weighted-F1 0.8344

Per-topic official test scores:

| Topic | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| book | 0.7807 | 0.9082 | 0.8396 | 98 |
| movie | 0.8974 | 0.7000 | 0.7865 | 100 |
| restaurant | 0.8519 | 0.9020 | 0.8762 | 102 |

The largest source of error is true `movie` misclassified as `book` (17 of the 49 errors, 34.7%).

## Notes and known quirks

- Taking the first 5,000 rows of Yelp sequentially left a geographic skew (`pittsburgh` shows up among the top `restaurant` features).
- The Books sample includes cookbook reviews, so terms like `recipes` and `cookbook` overlap with `restaurant` (contributing to errors like utterance 86).
- Because multiple sentences can come from the same review, some reviews may be split across `topic_train.tsv` and `topic_val.tsv`, which can slightly inflate validation metrics compared to a review-grouped split. The official test set is completely separate.

## References

- Pang, B., & Lee, L. (2005). *Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales.* ACL 2005 (`sentence polarity dataset v1.0`).
- Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation.* arXiv:2403.03952 (Amazon Reviews 2023).
- Yelp Open Dataset / `Yelp/yelp_review_full` on Hugging Face.
