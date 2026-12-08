import csv
import importlib
import unicodedata

import pandas as pd
from rapidfuzz import fuzz
from pathlib import Path

questions_path = Path(__file__).resolve().parent.parent / "data" / "questions" / "dev_questions.csv"
retrieve = importlib.import_module("06_retrieve")

with open(questions_path, encoding="UTF-8") as f:
    questions = [question for question in csv.DictReader(f) if question["answerable"] == "yes"]

def clean(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split()).lower()

def found_evidence(chunk, question):
    found = []
    for i in ["1", "2"]:
        quote = question[f"quote_{i}"]

        if quote and chunk["doc_id"] == question[f"doc_{i}"]:
            if fuzz.partial_ratio(clean(quote), clean(chunk["text"])) >= 90:
                found.append(i)

    return found

if __name__ == "__main__":
    rows = []

    for size in [300, 600]:
        index = retrieve.build_index(size)

        for question in questions:
            found = set()
            for chunk in index[0]:
                found.update(found_evidence(chunk, question))
            for i in ["1", "2"]:
                if question[f"quote_{i}"] and i not in found:
                    print("Evidence not found:", question["q_id"], "quote", i)

        for method in ["bm25", "dense"]:
            for k in [3,5,10]:
                for question in questions:
                    results = retrieve.search(index, question["question"], method, k)

                    needed = []
                    for i in ["1", "2"]:
                        if question[f"quote_{i}"]:
                            needed.append(i)

                    found = set()
                    first_rank = 0
                    relevant = 0
                    for rank, (chunk, score) in enumerate(results, start=1):
                        evidence = found_evidence(chunk, question)

                        if evidence:
                            relevant += 1
                            found.update(evidence)
                            if first_rank == 0:
                                first_rank = rank

                    rows.append({"size": size,
                                 "method": method,
                                 "k": k,
                                 "q_id": question["q_id"],
                                 "type": question["type"],
                                 "needed": len(needed),
                                 "found": len(found),
                                 "hit_any": int(len(found) > 0),
                                 "hit_all": int(len(found) == len(needed)),
                                 "rr": 1 / first_rank if first_rank else 0,
                                 "precision": relevant / k,
                                 "chunks": " ".join(chunk["chunk_id"] for chunk, score in results),
                                 "scores": " ".join(str(round(score, 4)) for chunk, score in results)
                                 })

    results_folder = Path(__file__).resolve().parent.parent / "results"
    table = pd.DataFrame(rows)
    table.to_csv(results_folder / "retrieval_per_dev_question.csv", index=False)

    summary = table.groupby(["size", "method", "k"])[["hit_any", "hit_all", "rr", "precision"]].mean().round(2)

    summary.to_csv(results_folder / "retrieval_metrics_dev_questions.csv")
    print(summary)