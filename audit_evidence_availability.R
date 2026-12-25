train <- read.csv(
  "data/processed/fever_train_normalized_evidence.csv",
  stringsAsFactors = FALSE
)

dev <- read.csv(
  "data/processed/fever_dev_normalized_evidence.csv",
  stringsAsFactors = FALSE
)

audit <- function(data, dataset_name) {
  cat("\n====================================\n")
  cat(dataset_name, "\n")
  cat("====================================\n")

  data$empty_evidence <- is.na(data$evidence_text) |
    trimws(data$evidence_text) == ""

  cat("\nRecords by label:\n")
  print(table(data$label))

  cat("\nEvidence availability by label:\n")
  print(with(data, table(label, empty_evidence)))

  cat("\nEvidence status by label:\n")
  print(with(data, table(label, evidence_status)))

  cat("\nPercentage with empty evidence by label:\n")
  print(round(
    prop.table(with(data, table(label, empty_evidence)), 1) * 100,
    2
  ))
}

audit(train, "TRAIN DATA")
audit(dev, "DEVELOPMENT DATA")

cat("\n====================================\n")
cat("EXISTING MODEL EVALUATION REPORTS\n")
cat("====================================\n")

reports <- c(
  "reports/claim_vs_evidence_model_comparison.csv",
  "reports/claim_vs_evidence_class_metrics.csv",
  "reports/s23_overall_metrics.csv",
  "reports/s23_class_metrics.csv"
)

for (f in reports) {
  if (file.exists(f)) {
    cat("\nREPORT:", f, "\n")
    print(read.csv(f))
  }
}
