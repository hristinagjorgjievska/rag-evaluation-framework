import csv
import importlib
import json
from pathlib import Path

import ollama
import pandas as pd

retrieval = importlib.import_module("07_evaluate_retrieval")

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "data" / "questions" / "dev_questions.csv"
ANSWERS = ROOT / "results" / "answers.jsonl"
JUDGE_MODEL = "qwen2.5:3b"
THRESHOLDS = {"bm25": 10.0, "dense": 0.6}

JUDGE_SCHEMA = {"type": "object",
                "properties": {"correct": {"type": "boolean"}},
                "required": ["correct"]}


def is_correct(question, answer):
    prompt = (f"Question: {question['question']}\n"
              f"Expected answer: {question['answer']}\n"
              f"Given answer: {answer}\n"
              "Is the given answer correct? It is correct if it contains the key information "
              "of the expected answer, even if it adds extra details.")
    response = ollama.chat(model=JUDGE_MODEL,
                           messages=[{"role": "user", "content": prompt}],
                           format=JUDGE_SCHEMA,
                           options={"temperature": 0, "seed": 42})
    return json.loads(response.message.content)["correct"]


def cites_evidence(row, question):
    size = row["config"].split("-")[0]
    for citation in row["citations"]:
        chunk = chunks[size].get(citation.strip("[] "))
        if chunk and retrieval.is_relevant(chunk, question):
            return True
    return False


with open(QUESTIONS, encoding="utf-8") as f:
    questions = {q["q_id"]: q for q in csv.DictReader(f)}

with open(ANSWERS, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

chunks = {}
for size in ["300", "600"]:
    with open(ROOT / "data" / "chunks" / f"chunks_{size}.jsonl", encoding="utf-8") as f:
        chunks[size] = {c["chunk_id"]: c for c in map(json.loads, f)}

for row in rows:
    question = questions[row["q_id"]]
    if question["answerable"] == "yes" and not row["abstain"]:
        row["correct"] = is_correct(question, row["answer"])
        row["cited"] = cites_evidence(row, question)

results = []
for config in sorted({row["config"] for row in rows}):
    for use_threshold in [False, True]:
        answerable = unanswerable = correct = cited = refused = abstained = 0
        for row in rows:
            if row["config"] != config:
                continue
            method = config.split("-")[1]
            abstain = row["abstain"] or (use_threshold and row["top_score"] < THRESHOLDS[method])
            if questions[row["q_id"]]["answerable"] == "yes":
                answerable += 1
                if abstain:
                    refused += 1
                else:
                    correct += row["correct"]
                    cited += row["cited"]
            else:
                unanswerable += 1
                abstained += abstain
        results.append({"config": config + ("-threshold" if use_threshold else ""),
                        "answer_accuracy": correct / answerable,
                        "citation_accuracy": cited / answerable,
                        "false_refusal": refused / answerable,
                        "abstention_accuracy": abstained / unanswerable,
                        "hallucination_rate": 1 - abstained / unanswerable})

table = pd.DataFrame(results).round(2)
table.to_csv(ROOT / "results" / "answer_metrics.csv", index=False)
print(table.to_string(index=False))