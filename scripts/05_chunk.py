import json
from pathlib import Path

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"
CHUNKS_FOLDER = DATA_FOLDER / "chunks"

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
manifest = pd.read_csv(DATA_FOLDER / "corpus_manifest.csv", dtype=str)

for size in [300, 600]:
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(tokenizer, chunk_size=size, chunk_overlap=0)

    count = 0
    with open(CHUNKS_FOLDER / f"chunks_{size}.jsonl", "w", encoding="UTF-8") as output:
        for document in manifest.itertuples():
            with open(DATA_FOLDER / "cleaned" / f"{document.doc_id}.json", encoding="UTF-8") as f:
                text = "\n\n".join(json.load(f)["pages"])

            for i, chunk in enumerate(splitter.split_text(text), start=1):
                record = {"chunk_id": f"{document.doc_id}-chunk{i:03d}", "doc_id": document.doc_id,
                                                                     "title": document.title,
                                                                     "text": chunk}
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1

    print(size, "tokens:", count, "parts")