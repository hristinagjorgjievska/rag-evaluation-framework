import hashlib
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_FOLDER = Path(__file__).resolve().parent.parent / "data" / "chunks"
MODEL_NAME = "BAAI/bge-m3"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"

model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION)


def words(text):
    return re.findall(r"\w+", text.lower())

def build_index(size):
    with open(CHUNKS_FOLDER / f"chunks_{size}.jsonl", encoding="UTF-8") as f:
        chunks = [json.loads(line) for line in f]

    bm25 = BM25Okapi([words(chunk["text"]) for chunk in chunks])

    texts = [chunk["text"] for chunk in chunks]
    fingerprint = {"model": MODEL_NAME,
                   "revision": MODEL_REVISION,
                   "chunks": len(texts),
                   "hash": hashlib.sha256(json.dumps(texts).encode("UTF-8")).hexdigest()}

    path = CHUNKS_FOLDER / f"embeddings_{size}.npy"
    info_path = CHUNKS_FOLDER / f"embeddings_{size}.json"

    saved = None
    if path.exists() and info_path.exists():
        with open(info_path, encoding="UTF-8") as f:
            saved = json.load(f)

    if saved != fingerprint:
        print("Computing embeddings for", size)
        np.save(path, model.encode(texts, normalize_embeddings=True))

        with open(info_path, "w", encoding="UTF-8") as f:
            json.dump(fingerprint, f, indent=2)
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
