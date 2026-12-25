import gc
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "fever_dev_normalized_evidence.csv"
OUT = ROOT / "evaluation" / "fever_model_comparison"

MODELS = {
    "distilroberta": "cross-encoder/nli-distilroberta-base",
    "deberta_fever_anli": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
}

LABEL_MAP = {
    "entailment": "SUPPORTS",
    "contradiction": "REFUTES",
    "neutral": "NOT_ENOUGH_INFO"
}

BATCH_SIZE = 16
MAX_LENGTH = 256

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    df = pd.read_csv(DATA)
    df = df[df["evidence_status"] == "complete"].copy()
    df = df[df["label"].isin(["SUPPORTS", "REFUTES"])].copy()
    df = df.dropna(subset=["claim", "evidence_text"]).reset_index(drop=True)

    print("Evaluation records:", len(df))
    print("Class distribution:")
    print(df["label"].value_counts().to_string())

    device = torch.device("cpu")
    summary = []

    for model_key, model_name in MODELS.items():
        checkpoint = OUT / f"{model_key}_predictions.csv"
        partial = OUT / f"{model_key}_checkpoint.csv"

        print(f"\n{'=' * 65}")
        print("MODEL:", model_name)

        if checkpoint.exists():
            saved = pd.read_csv(checkpoint)
            if len(saved) == len(df) and saved["id"].equals(df["id"]):
                print("Completed predictions already exist. Skipping model.")
                predictions = saved["prediction"].tolist()
            else:
                print("Existing predictions do not match dataset. Stopping.")
                raise RuntimeError(f"Checkpoint mismatch: {checkpoint}")
        else:
            if partial.exists():
                saved = pd.read_csv(partial)
                if not saved["id"].equals(df["id"].iloc[:len(saved)].reset_index(drop=True)):
                    raise RuntimeError(f"Partial checkpoint mismatch: {partial}")
                predictions = saved["prediction"].tolist()
                print("Resuming from:", len(predictions))
            else:
                predictions = []

            tokenizer = AutoTokenizer.from_pretrained(
                model_name, cache_dir=r"D:\TruthLens_NLI\model_cache"
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, cache_dir=r"D:\TruthLens_NLI\model_cache"
            )
            model.to(device)
            model.eval()

            for start in range(len(predictions), len(df), BATCH_SIZE):
                batch = df.iloc[start:start + BATCH_SIZE]
                encoded = tokenizer(
                    batch["evidence_text"].astype(str).tolist(),
                    batch["claim"].astype(str).tolist(),
                    truncation=True,
                    max_length=MAX_LENGTH,
                    padding=True,
                    return_tensors="pt"
                )
                with torch.no_grad():
                    logits = model(**encoded).logits
                    predicted_ids = torch.argmax(logits, dim=-1).tolist()

                id2label = model.config.id2label
                batch_predictions = []

                for pred_id in predicted_ids:
                    label = str(id2label[pred_id]).lower()
                    if label not in LABEL_MAP:
                        raise ValueError(f"Unexpected model label: {label}")
                    batch_predictions.append(LABEL_MAP[label])

                predictions.extend(batch_predictions)

                if len(predictions) % 256 == 0 or len(predictions) == len(df):
                    pd.DataFrame({
                        "id": df["id"].iloc[:len(predictions)].tolist(),
                        "prediction": predictions
                    }).to_csv(partial, index=False)
                    print(f"Processed {len(predictions)}/{len(df)}")

            pd.DataFrame({
                "id": df["id"].tolist(),
                "prediction": predictions
            }).to_csv(checkpoint, index=False)

            if partial.exists():
                partial.unlink()

            del model, tokenizer
            gc.collect()

        y_true = df["label"].tolist()
        accuracy = accuracy_score(y_true, predictions)

        macro_f1 = f1_score(
            y_true, predictions,
            labels=["SUPPORTS", "REFUTES"],
            average="macro",
            zero_division=0
        )

        report = classification_report(
            y_true, predictions,
            labels=["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"],
            output_dict=True,
            zero_division=0
        )

        matrix = confusion_matrix(
            y_true, predictions,
            labels=["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
        )

        result = {
            "model": model_name,
            "records": len(df),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "classification_report": report,
            "confusion_matrix_labels": ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"],
            "confusion_matrix": matrix.tolist()
        }

        result_path = OUT / f"{model_key}_metrics.json"
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

        summary.append({
            "model": model_key,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "supports_f1": report["SUPPORTS"]["f1-score"],
            "refutes_f1": report["REFUTES"]["f1-score"]
        })

        print("\nAccuracy:", round(accuracy, 4))
        print("Macro F1:", round(macro_f1, 4))
        print("\nClassification report:")
        print(classification_report(y_true, predictions, zero_division=0))
        print("Confusion matrix:")
        print(matrix)

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(OUT / "model_comparison_summary.csv", index=False)

    print("\n========== FINAL COMPARISON ==========")
    print(summary_df.to_string(index=False))
    print("\nResults saved in:", OUT)

if __name__ == "__main__":
    main()



