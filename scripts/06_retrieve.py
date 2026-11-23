import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_FOLDER = Path(__file__).resolve().parent.parent / "data" / "chunks"
model = SentenceTransformer("BAAI/bge-m3")

def words(text):
    return re.findall(r"\w+", text.lower())

def build_index(size):
    with open(CHUNKS_FOLDER / f"chunks_{size}.jsonl", encoding="UTF-8") as f:
        chunks = [json.loads(line) for line in f]

    bm25 = BM25Okapi([words(chunk["text"]) for chunk in chunks])

    path = CHUNKS_FOLDER / f"embeddings_{size}.npy"
    if not path.exists():
        texts = [chunk["text"] for chunk in chunks]
        np.save(path, model.encode(texts, normalize_embeddings=True))
    vectors = np.load(path)

    return chunks, bm25, vectors

def search(index, question, method, k):
    chunks, bm25, vectors = index
    if method == "bm25":
        scores = bm25.get_scores(words(question))
    else:
        scores = vectors @ model.encode(question, normalize_embeddings=True)

    best = np.argsort(-scores)[:k]

    return [(chunks[i], float(scores[i])) for i in best]
