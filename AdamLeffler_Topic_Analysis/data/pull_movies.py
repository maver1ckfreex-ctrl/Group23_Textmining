from pathlib import Path
import re
import nltk
import pandas as pd

nltk.download("sentence_polarity")
corp_dir = Path(nltk.data.find("corpora/sentence_polarity"))

def clean_spacing(text: str) -> str:
    text = re.sub(r"\s+([.,!?;:%\)\]])", r"\1", text)
    text = re.sub(r"([\(\[])\s+", r"\1", text)
    text = re.sub(r"\s+n\s*'\s*t\b", "n't", text)
    text = re.sub(r"\s+'\s*(s|re|ve|ll|d|m|t)\b", r"'\1", text)
    return re.sub(r"\s+", " ", text).strip()

rows = []
for fname, label in [("rt-polarity.pos", "pos"), ("rt-polarity.neg", "neg")]:
    fpath = corp_dir / fname
    with fpath.open("r", encoding="latin-1") as f:
        for line in f:
            line = clean_spacing(line)
            if line:
                rows.append({"label": label, "text": line})

out_path = Path(__file__).resolve().parent / "movies_sample.tsv"
df = pd.DataFrame(rows)
df.to_csv(out_path, sep="\t", index=False)

print(f"Saved {len(df)} rows -> {out_path}")
print("\nSample rows:")
print(df.sample(5, random_state=42).to_string(index=False))