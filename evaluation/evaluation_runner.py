import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVALUATION = ROOT / "evaluation"
RESULTS = EVALUATION / "results"

BENCHMARK = EVALUATION / "claim_benchmark.csv"
PIPELINE = Path(r"D:\TruthLens_NLI\scripts\47_tavily_retrieve_and_nli.py")
PREDICTIONS = RESULTS / "predictions.csv"

RESULTS.mkdir(parents=True, exist_ok=True)

with BENCHMARK.open("r", encoding="utf-8-sig", newline="") as f:
    claims = list(csv.DictReader(f))

limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(claims)
if limit < 1:
    raise ValueError("Limit must be at least 1.")
claims_to_run = claims[:limit]

completed = {}

for row in claims:
    result_file = RESULTS / f"claim_{int(row['id']):02d}.json"

    if result_file.exists():
        try:
            saved = json.loads(result_file.read_text(encoding="utf-8"))
            if saved.get("verdict") in [
                "SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"
            ]:
                completed[row["id"]] = saved
        except (json.JSONDecodeError, OSError):
            pass

def save_predictions():
    with PREDICTIONS.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "claim", "expected_label", "predicted_label", "status"
        ])

        for row in claims:
            result = completed.get(row["id"])
            if result:
                writer.writerow([
                    row["id"],
                    row["claim"],
                    row["expected_label"],
                    result["verdict"],
                    result.get("status", "")
                ])

print("TruthLens Evaluation Runner")
print("Total claims:", len(claims))
print("Already completed:", len(completed))
print("Remaining:", len(claims) - len(completed))
print("No API requests are made during setup.")

for row in claims_to_run:
    claim_id = row["id"]

    if claim_id in completed:
        print(f"SKIPPING claim {claim_id}: already completed")
        continue

    input_file = RESULTS / f"input_{int(claim_id):02d}.json"
    output_file = RESULTS / f"claim_{int(claim_id):02d}.json"

    input_file.write_text(
        json.dumps({"claim": row["claim"]}, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\nRunning claim {claim_id}: {row['claim']}")

    try:
        process = subprocess.run(
            [
                sys.executable,
                str(PIPELINE),
                str(input_file),
                str(output_file)
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600
        )

        print(process.stdout)

        if process.returncode != 0:
            print("ERROR:", process.stderr[-2000:])
            print("Stopping to protect remaining credits.")
            break

        result = json.loads(output_file.read_text(encoding="utf-8"))

        if result.get("verdict") not in [
            "SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"
        ]:
            print("Unexpected result. Stopping.")
            break

        completed[claim_id] = result
        save_predictions()

        print("Saved prediction:", result["verdict"])
        print("Progress:", len(completed), "/", len(claims))

    except subprocess.TimeoutExpired:
        print("TIMEOUT. Stopping evaluation.")
        break
    except Exception as error:
        print("ERROR:", error)
        print("Stopping evaluation.")
        break

save_predictions()

print("\nEvaluation runner finished.")
print("Completed:", len(completed), "/", len(claims))
print("Predictions:", PREDICTIONS)