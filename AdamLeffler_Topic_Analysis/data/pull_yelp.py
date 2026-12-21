import os
import itertools
import pandas as pd
from datasets import load_dataset

os.makedirs("data/raw", exist_ok=True)

print("Streaming Yelp reviews...")
yelp = load_dataset("Yelp/yelp_review_full", split="train", streaming=True)
df_yelp = pd.DataFrame(itertools.islice(yelp, 5000))
df_yelp.to_csv("data/raw/yelp_sample.tsv", sep="\t", index=False)
print(f"Saved {len(df_yelp)} rows -> data/raw/yelp_sample.tsv")

print("Streaming Amazon Books reviews...")
books = load_dataset(
    "json",
    data_files="https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/review_categories/Books.jsonl.gz",
    split="train",
    streaming=True,
)
df_books = pd.DataFrame(itertools.islice(books, 5000))
df_books[["rating", "title", "text"]].to_csv("data/raw/books_sample.tsv", sep="\t", index=False)
print(f"Saved {len(df_books)} rows -> data/raw/books_sample.tsv")
