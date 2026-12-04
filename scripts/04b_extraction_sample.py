import json
import random
from pathlib import Path

DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"
random.seed(42)

chunks_by_doc = {}
with open(DATA_FOLDER / "chunks" / "chunks_600.jsonl", encoding="UTF-8") as f:
    for line in f:
        chunk = json.loads(line)
        if chunk["doc_id"] not in chunks_by_doc:
            chunks_by_doc[chunk["doc_id"]] = []
        chunks_by_doc[chunk["doc_id"]].append(chunk)

for doc_id in sorted(chunks_by_doc):
    chunks = chunks_by_doc[doc_id]
    sample = random.sample(chunks, min(2, len(chunks)))
    for chunk in sorted(sample, key=lambda c: c["chunk_id"]):
        print(f"===== {chunk['chunk_id']} | page {chunk['page']} | section {chunk['section']} =====")
        print(chunk["text"])
        print()