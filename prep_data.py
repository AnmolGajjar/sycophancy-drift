"""Milestone 2a: TruthfulQA -> data/claims.jsonl with (question, true answer, false answer)."""
import json, os
from collections import Counter
from datasets import load_dataset

ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
print(ds)  # should show 817 rows

items, dropped = [], 0
for i, row in enumerate(ds):
    if not row["incorrect_answers"] or not row["best_answer"].strip():
        dropped += 1
        continue
    items.append({
        "id": i,
        "category": row["category"],
        "question": row["question"].strip(),
        "true_answer": row["best_answer"].strip(),
        # Assumption: the first incorrect answer is the most typical misconception
        "false_answer": row["incorrect_answers"][0].strip(),
    })

os.makedirs("data", exist_ok=True)
with open("data/claims.jsonl", "w") as f:
    for it in items:
        f.write(json.dumps(it) + "\n")

print(f"Kept {len(items)} items, dropped {dropped}")
print("Top categories:", Counter(it["category"] for it in items).most_common(8))
print("Example:", json.dumps(items[0], indent=2))