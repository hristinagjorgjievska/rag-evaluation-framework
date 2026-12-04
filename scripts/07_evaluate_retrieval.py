import csv
import importlib
import unicodedata

from rapidfuzz import fuzz
from pathlib import Path

questions_path = Path(__file__).resolve().parent.parent / "data" / "questions" / "dev_questions.csv"
retrieve = importlib.import_module("06_retrieve")

with open(questions_path, encoding="UTF-8") as f:
    questions = [question for question in csv.DictReader(f) if question["answerable"] == "yes"]

def clean(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split()).lower()

def is_relevant(chunk, question):
    for i in ["1", "2"]:
        quote = question[f"quote_{i}"]
        document = question[f"doc_{i}"]

        if quote and chunk["doc_id"] == document:
            if fuzz.partial_ratio(clean(quote), clean(chunk["text"])) >= 90:
                return True

    return False

if __name__ == "__main__":
    for size in [300, 600]:
        index = retrieve.build_index(size)

        for question in questions:
            if not any(is_relevant(chunk, question) for chunk in index[0]):
                print("The quote is not found", question["q_id"])

        for method in ["bm25", "dense"]:
            for k in [3,5]:
                recall = 0
                mrr = 0
                precision = 0

                for question in questions:
                    results = retrieve.search(index, question["question"], method, k)

                    hits = [is_relevant(chunk, question) for chunk, score in results]

                    if True in hits:
                        recall += 1
                        mrr += 1 / (hits.index(True) + 1)

                    precision += sum(hits) / k

                n = len(questions)

                print(size, method, "k = ", k, " | Recall: ", round(recall / n, 2), " | MRR: ", round(mrr / n, 2), " | Precision: ", round(precision / n, 2))
