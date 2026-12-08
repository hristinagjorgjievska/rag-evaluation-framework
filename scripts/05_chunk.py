import json
from pathlib import Path

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

import re
from bisect import bisect_right

DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"
CHUNKS_FOLDER = DATA_FOLDER / "chunks"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3", revision=MODEL_REVISION)
manifest = pd.read_csv(DATA_FOLDER / "corpus_manifest.csv", dtype=str)

for size in [300, 600]:
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(tokenizer, chunk_size=size, chunk_overlap=0)

    count = 0
    with open(CHUNKS_FOLDER / f"chunks_{size}.jsonl", "w", encoding="UTF-8") as output:
        for document in manifest.itertuples():
            with open(DATA_FOLDER / "cleaned" / f"{document.doc_id}.json", encoding="UTF-8") as f:
                pages = json.load(f)["pages"]
                text = "\n\n".join(pages)

                starts = [0]
                for page in pages[:-1]:
                    starts.append(starts[-1] + len(page) + 2)

                headings = []
                for match in re.finditer(r"(?m)^(?:(?:1\d|[1-9])(?:\.[\d.]*)?[ \t]+|(?:1\d|[1-9])\.[\d.]*\n)[A-Z][A-Za-z -][^\n]{0,60}$", text):
                    headings.append((match.start(), match.group().replace("\n", " ")))

                last = 0
                for i, chunk in enumerate(splitter.split_text(text), start=1):
                    position = text.find(chunk, last)
                    last = position
                    page_start = bisect_right(starts, position)
                    page_end = bisect_right(starts, position + len(chunk) - 1)

                    section = ""
                    if document.source_type == "slides":
                        section = pages[page_start - 1].strip().split("\n")[0]
                    else:
                        for start, title in headings:
                            if start <= position:
                                section = title

                    record = {"chunk_id": f"{document.doc_id}-chunk{i:03d}",
                              "doc_id": document.doc_id,
                              "title": document.title,
                              "page_start": page_start,
                              "page_end": page_end,
                              "section": section,
                              "text": chunk}
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1

    print(size, "tokens:", count, "parts")