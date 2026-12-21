from pathlib import Path
import json
import zlib
import pandas as pd
import requests

OUT_DIR = Path(__file__).resolve().parent
URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Books.jsonl"
TARGET_ROWS = 5000

decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
byte_buffer = b""
rows = []
is_gzip = None

with requests.get(
    URL,
    stream=True,
    timeout=30,
    headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"},
) as resp:
    print(f"HTTP {resp.status_code}")
    resp.raise_for_status()
    for chunk in resp.iter_content(chunk_size=65536):
        if not chunk:
            continue
        if is_gzip is None:
            is_gzip = chunk[:2] == b"\x1f\x8b"
        byte_buffer += decompressor.decompress(chunk) if is_gzip else chunk
        while b"\n" in byte_buffer:
            raw_line, byte_buffer = byte_buffer.split(b"\n", 1)
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            item = json.loads(line)
            rows.append({
                "rating": item.get("rating"),
                "title": item.get("title", ""),
                "text": item.get("text", ""),
            })
            if len(rows) >= TARGET_ROWS:
                break
        if len(rows) >= TARGET_ROWS:
            break

out_path = OUT_DIR / "books_sample.tsv"
pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)
print(f"Saved {len(rows)} rows -> {out_path}")