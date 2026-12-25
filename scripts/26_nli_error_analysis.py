import csv
import random
import torch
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

print("\n========== INCORRECT PREDICTIONS ==========")

with torch.no_grad():
    for i, row in enumerate(sample, 1):
        inputs = tokenizer(
            row["evidence_text"],
            row["claim"],
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0]
        pred_id = int(torch.argmax(probabilities))
        predicted = label_map[model.config.id2label[pred_id]]

        if predicted != row["label"]:
            print("\n----------------------------------------")
            print("SAMPLE NUMBER:", i)
            print("ID:", row["id"])
            print("ACTUAL:", row["label"])
            print("PREDICTED:", predicted)
            print("PROBABILITIES:", {
                model.config.id2label[j]: round(float(probabilities[j]), 4)
                for j in range(3)
            })
            print("CLAIM:", row["claim"])
            print("EVIDENCE:", row["evidence_text"][:1000])

print("\n========== ERROR ANALYSIS COMPLETE ==========")
