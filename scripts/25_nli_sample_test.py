import csv
import random
import torch
from collections import Counter
from transformers import AutoTokenizer, AutoModelForSequenceClassification

path = "data/processed/fever_dev_normalized_evidence.csv"

with open(path, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

eligible = [
    r for r in rows
    if r["evidence_status"] == "complete"
    and r["label"] in ("SUPPORTS", "REFUTES")
]

rng = random.Random(42)
sample = []

for label in ("SUPPORTS", "REFUTES"):
    group = [r for r in eligible if r["label"] == label]
    sample.extend(rng.sample(group, 20))

rng.shuffle(sample)

name = "cross-encoder/nli-distilroberta-base"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name)
model.eval()

label_map = {
    "entailment": "SUPPORTS",
    "contradiction": "REFUTES",
    "neutral": "NOT ENOUGH INFO"
}

premises = [r["evidence_text"] for r in sample]
hypotheses = [r["claim"] for r in sample]

inputs = tokenizer(
    premises,
    hypotheses,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
)

with torch.no_grad():
    logits = model(**inputs).logits
    predictions = torch.argmax(logits, dim=1).tolist()

correct = 0
class_total = Counter()
class_correct = Counter()
confusion = Counter()

print("\n========== SAMPLE PREDICTIONS ==========")

for i, (row, pred_id) in enumerate(zip(sample, predictions), 1):
    nli_label = model.config.id2label[pred_id]
    predicted = label_map[nli_label]
    actual = row["label"]
    is_correct = predicted == actual

    correct += is_correct
    class_total[actual] += 1
    class_correct[actual] += is_correct
    confusion[(actual, predicted)] += 1

    print(
        f"{i:02d}. Actual: {actual:8s} | "
        f"Predicted: {predicted:8s} | "
        f"{'CORRECT' if is_correct else 'WRONG'}"
    )

print("\n========== PRELIMINARY RESULTS ==========")
print("Total examples:", len(sample))
print("Correct:", correct)
print("Accuracy:", round(correct / len(sample), 4))

for label in ("SUPPORTS", "REFUTES"):
    print(
        label,
        "accuracy:",
        round(class_correct[label] / class_total[label], 4)
    )

print("\n========== CONFUSION MATRIX ==========")
print("Actual / Predicted | SUPPORTS | REFUTES | NOT ENOUGH INFO")

for actual in ("SUPPORTS", "REFUTES"):
    print(
        actual, "|",
        confusion[(actual, "SUPPORTS")], "|",
        confusion[(actual, "REFUTES")], "|",
        confusion[(actual, "NOT ENOUGH INFO")]
    )
