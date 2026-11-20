import json
from pathlib import Path

import pandas as pd

DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"
RESULTS_FOLDER = DATA_FOLDER.parent / "results"

def count_words(folder, doc_id):
    with open(DATA_FOLDER / folder / f"{doc_id}.json", encoding="utf-8") as f:
        document = json.load(f)

    word_count = 0
    for page in document["pages"]:
        word_count += len(page.split())

    return word_count


manifest = pd.read_csv(DATA_FOLDER / "corpus_manifest.csv", dtype=str)

words_before = []
words_after = []
for doc_id in manifest["doc_id"]:
    words_before.append(count_words("extracted", doc_id))
    words_after.append(count_words("cleaned", doc_id))

manifest["before cleaning"] = words_before
manifest["after cleaning"] = words_after

table = manifest.groupby("source_type")[["before cleaning", "after cleaning"]].sum()
table.loc["total"] = table.sum()

removed = table["before cleaning"] - table["after cleaning"]
table["removed %"] = (100 * removed / table["before cleaning"]).round(1)

table.to_csv(RESULTS_FOLDER / "cleaning_statistics.csv")