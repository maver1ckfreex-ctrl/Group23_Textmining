import html
import os
import re
import nltk
import pandas as pd
from nltk.tokenize import sent_tokenize
from sklearn.model_selection import train_test_split

# make sure sentence tokenizer data is available (use "punkt" on older NLTK)
nltk.download("punkt_tab", quiet=True)

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
MIN_WORDS = 8
MAX_WORDS = 40
MAX_PER_TOPIC = 4000

# yelp covers non-food businesses too, so keep reviews that mention dining/food
FOOD_TERMS = re.compile(
    r"\b(restaurant|food|menu|waiter|waitress|server|dinner|lunch|breakfast|"
    r"brunch|dish|dishes|meal|appetizer|dessert|chef|kitchen|bistro|cafe|"
    r"diner|pizza|burger|sushi|pasta|taco|steak|soup|salad|delicious|tasty|"
    r"reservation|entree|takeout)\b",
    re.IGNORECASE,
)


def clean_sentence(text):
    text = html.unescape(str(text))
    text = text.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.lower() 

    # fix spacing around punctuation from pre-tokenized text
    text = re.sub(r"\s+([.,!?;:%\)\]])", r"\1", text)
    text = re.sub(r"([\(\[])\s+", r"\1", text)
    text = re.sub(r"\s+n\s*'\s*t\b", "n't", text)
    text = re.sub(r"\s+'\s*(s|re|ve|ll|d|m|t)\b", r"'\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_sentences(filepath, topic, split_sents=True, pattern=None):
    sep = "\t" if filepath.endswith(".tsv") else ","
    df = pd.read_csv(filepath, sep=sep, low_memory=False)
    reviews = df["text"].dropna().astype(str).tolist()
    print(f"{topic}: {len(reviews)} raw rows")

    if pattern is not None:
        reviews = [r for r in reviews if pattern.search(r)]
        print(f"{topic}: {len(reviews)} rows after keyword filter")

    sentences = []
    for rev in reviews:
        rev = html.unescape(rev).replace("\\n", " ")
        rev = re.sub(r"<[^>]+>", " ", rev)
        parts = sent_tokenize(rev) if split_sents else [rev]

        for part in parts:
            s = clean_sentence(part)
            n_words = len(s.split())
            if MIN_WORDS <= n_words <= MAX_WORDS and any(c.isalpha() for c in s):
                sentences.append(s)

    out = pd.DataFrame({"text": sentences, "topic": topic}).drop_duplicates("text")
    print(f"{topic}: {len(out)} unique sentences ({MIN_WORDS}-{MAX_WORDS} words)")
    return out


movies = get_sentences(
    os.path.join(RAW_DIR, "movies_sample.tsv"), "movie", split_sents=False
)
restaurants = get_sentences(
    os.path.join(RAW_DIR, "yelp_sample.tsv"),
    "restaurant",
    split_sents=True,
    pattern=FOOD_TERMS,
)
books = get_sentences(
    os.path.join(RAW_DIR, "books_sample.tsv"), "book", split_sents=True
)

# drop anything that somehow shows up under multiple topics
combined = pd.concat([movies, restaurants, books], ignore_index=True)
overlap = combined[combined.duplicated("text", keep=False)]["text"]
if len(overlap) > 0:
    print(f"Dropping {overlap.nunique()} overlapping sentences across topics")
    movies = movies[~movies["text"].isin(overlap)]
    restaurants = restaurants[~restaurants["text"].isin(overlap)]
    books = books[~books["text"].isin(overlap)]

n = min(len(movies), len(restaurants), len(books), MAX_PER_TOPIC)
print(f"\nSampling {n} sentences per topic ({n * 3} total)")

dataset = pd.concat(
    [
        movies.sample(n, random_state=SEED),
        restaurants.sample(n, random_state=SEED),
        books.sample(n, random_state=SEED),
    ],
    ignore_index=True,
)

train_df, val_df = train_test_split(
    dataset, test_size=0.2, stratify=dataset["topic"], random_state=SEED
)

train_path = os.path.join(OUT_DIR, "topic_train.tsv")
val_path = os.path.join(OUT_DIR, "topic_val.tsv")
train_df.to_csv(train_path, sep="\t", index=False)
val_df.to_csv(val_path, sep="\t", index=False)

print(f"\nSaved train ({len(train_df)}) and val ({len(val_df)}) splits.")
print("\nTrain distribution:")
print(train_df["topic"].value_counts())

for topic in ["book", "movie", "restaurant"]:
    print(f"\n--- {topic} examples ---")
    for text in train_df[train_df["topic"] == topic]["text"].sample(3, random_state=SEED):
        print(" ", text)