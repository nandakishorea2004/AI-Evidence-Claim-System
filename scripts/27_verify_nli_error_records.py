import csv
import json

target_ids = {
    "2414", "145306", "191249", "200033", "137956",
    "136131", "5826", "171075", "79437", "175448",
    "154608", "140442", "93624"
}

normalized = {}

with open(
    "data/processed/fever_dev_normalized_evidence.csv",
    encoding="utf-8-sig",
    newline=""
) as f:
    for row in csv.DictReader(f):
        if row["id"] in target_ids:
            normalized[row["id"]] = row

original = {}

with open("data/dev.jsonl", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        record_id = str(record["id"])

        if record_id in target_ids:
            original[record_id] = record

print("Original records found:", len(original))
print("Normalized records found:", len(normalized))

for record_id in sorted(target_ids):
    print("\n" + "=" * 75)
    print("ID:", record_id)

    if record_id not in original or record_id not in normalized:
        print("RECORD MISSING")
        continue

    raw = original[record_id]
    clean = normalized[record_id]

    print("Original label:", raw.get("label"))
    print("Normalized label:", clean["label"])
    print("Original claim:", raw.get("claim"))
    print("Normalized claim:", clean["claim"])
    print("Labels match:", raw.get("label") == clean["label"])
    print("Claims match:", raw.get("claim") == clean["claim"])

    print("\nOriginal evidence annotations:")
    print(json.dumps(raw.get("evidence"), ensure_ascii=False))

    print("\nNormalized evidence status:", clean["evidence_status"])
    print("Normalized evidence group:", clean["evidence_group_number"])
    print("Normalized evidence text:", clean["evidence_text"][:700])
