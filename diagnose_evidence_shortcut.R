dev <- read.csv(
  "data/processed/fever_dev_normalized_evidence.csv",
  stringsAsFactors = FALSE
)

dev$empty_evidence <- is.na(dev$evidence_text) |
  trimws(dev$evidence_text) == ""

# Baseline A: predict NEI whenever evidence is empty;
# otherwise predict SUPPORTS.
dev$shortcut_prediction <- ifelse(
  dev$empty_evidence,
  "NOT ENOUGH INFO",
  "SUPPORTS"
)

cat("\n=== EVIDENCE-AVAILABILITY SHORTCUT ===\n")

cat("\nConfusion matrix:\n")
print(table(
  Actual = dev$label,
  Predicted = dev$shortcut_prediction
))

cat("\nAccuracy:\n")
print(mean(dev$label == dev$shortcut_prediction))

cat("\nActual label distribution among records with evidence:\n")
print(table(dev$label[!dev$empty_evidence]))

cat("\nEvidence length summary by label:\n")
dev$evidence_length <- nchar(dev$evidence_text)

print(aggregate(
  evidence_length ~ label,
  data = dev,
  FUN = function(x) c(
    mean = round(mean(x), 1),
    median = median(x),
    min = min(x),
    max = max(x)
  )
))

cat("\n=== END OF DIAGNOSTIC ===\n")
