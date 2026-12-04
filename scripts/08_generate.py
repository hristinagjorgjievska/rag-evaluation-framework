import csv
import importlib
import json
import time
from pathlib import Path

import ollama

retrieve = importlib.import_module("06_retrieve")

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "data" / "questions" / "dev_questions.csv"
OUTPUT = ROOT / "results" / "answers.jsonl"
MODEL = "llama3.2:3b"

BASE_PROMPT = """Answer the question using only the context below.
Cite the ids of the chunks you used.

Context:
{context}

Question: {question}"""

ABSTAIN_PROMPT = BASE_PROMPT.replace(
    "Cite the ids of the chunks you used.",
    "Cite the ids of the chunks you used. If the context does not contain the answer, "
    "set abstain to true and do not answer from your own knowledge.")

SCHEMA = {"type": "object",
          "properties": {"answer": {"type": "string"},
                         "citations": {"type": "array", "items": {"type": "string"}},
                         "abstain": {"type": "boolean"}},
          "required": ["answer", "citations", "abstain"]}


def ask(index, question, method, k, prompt):
    results = retrieve.search(index, question, method, k)
    context = "\n\n".join(f"[{chunk['chunk_id']}]\n{chunk['text']}" for chunk, score in results)
    response = ollama.chat(model=MODEL,
                           messages=[{"role": "user", "content": prompt.format(context=context, question=question)}],
                           format=SCHEMA,
                           options={"temperature": 0, "seed": 42})
    answer = json.loads(response.message.content)
    answer["retrieved"] = [chunk["chunk_id"] for chunk, score in results]
    answer["top_score"] = results[0][1]
    return answer


with open(QUESTIONS, encoding="utf-8") as f:
    questions = list(csv.DictReader(f))
    questions = questions[:3] + questions[-2:]

done = set()
if OUTPUT.exists():
    with open(OUTPUT, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            done.add((row["config"], row["q_id"]))

with open(OUTPUT, "a", encoding="utf-8") as out:
    for size in [600]:
        index = retrieve.build_index(size)
        for method in ["dense"]:
            for k in [5]:
                for prompt_name, prompt in [("base", BASE_PROMPT), ("abstain", ABSTAIN_PROMPT)]:
                    config = f"{size}-{method}-k{k}-{prompt_name}"
                    for q in questions:
                        if (config, q["q_id"]) in done:
                            continue
                        row = {"config": config, "q_id": q["q_id"]}
                        row.update(ask(index, q["question"], method, k, prompt))
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out.flush()
                        time.sleep(1)
                    print("done:", config)