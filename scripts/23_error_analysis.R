
# ============================================================
# SCRIPT 23: ERROR ANALYSIS
# Project: TruthLens - AI Hallucination Detection
# ============================================================

suppressPackageStartupMessages({
  library(quanteda)
  library(Matrix)
  library(glmnet)
})

cat("Starting Script 23: Error Analysis\n\n")

# ------------------------------------------------------------
# 1. Project paths
# ------------------------------------------------------------

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"

dev_file <- file.path(
  project_dir,
  "data/processed/fever_dev_normalized_evidence.csv"
)

model_file <- file.path(
  project_dir,
  "models/claim_only_threshold_tuned_s22.rds"
)

report_dir <- file.path(project_dir, "reports")

dir.create(
  report_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

# ------------------------------------------------------------
# 2. Check required files
# ------------------------------------------------------------

if (!file.exists(dev_file)) {
  stop("Development dataset not found: ", dev_file)
}

if (!file.exists(model_file)) {
  stop(
    "Script 22 model not found. Run scripts/22_threshold_tuning.R first."
  )
}

# ------------------------------------------------------------
# 3. Load saved model and development data
# ------------------------------------------------------------

saved <- readRDS(model_file)

dev_data <- read.csv(
  dev_file,
  stringsAsFactors = FALSE
)

required_columns <- c(
  "id",
  "claim",
  "label",
  "evidence_group_complete"
)

missing_columns <- setdiff(
  required_columns,
  names(dev_data)
)

if (length(missing_columns) > 0) {
  stop(
    "Missing dataset columns: ",
    paste(missing_columns, collapse = ", ")
  )
}

# Use the same complete-evidence binary subset as Script 22.
dev_data <- dev_data[
  dev_data$label %in% c("SUPPORTS", "REFUTES") &
    dev_data$evidence_group_complete %in% TRUE,
]

dev_data$claim[is.na(dev_data$claim)] <- ""

dev_data <- dev_data[
  !is.na(dev_data$claim),
]

cat("Development records:", nrow(dev_data), "\n")
cat("Saved threshold:", saved$threshold, "\n")
cat("Saved vocabulary size:", length(saved$vocabulary), "\n\n")

# ------------------------------------------------------------
# 4. Convert claims to sparse TF-IDF features
# Use the vocabulary and IDF saved by Script 22.
# ------------------------------------------------------------

make_tokens <- function(text) {
  tokens(
    corpus(text),
    remove_punct = TRUE,
    remove_symbols = TRUE,
    remove_numbers = FALSE
  ) |>
    tokens_tolower()
}

dev_tokens <- make_tokens(dev_data$claim)

dev_dfm <- dfm(dev_tokens)

dev_dfm <- dfm_match(
  dev_dfm,
  features = saved$vocabulary
)

dev_matrix <- as(dev_dfm, "dgCMatrix")

if (ncol(dev_matrix) != length(saved$idf)) {
  stop("Feature count does not match the saved IDF weights.")
}

weighted_matrix <- dev_matrix %*%
  Diagonal(x = as.numeric(saved$idf))

row_norms <- sqrt(rowSums(weighted_matrix ^ 2))
row_norms[row_norms == 0] <- 1

dev_matrix <- Diagonal(x = 1 / row_norms) %*%
  weighted_matrix

# ------------------------------------------------------------
# 5. Predict using the saved Script 22 model
# ------------------------------------------------------------

refutes_probability <- as.numeric(
  predict(
    saved$model,
    newx = dev_matrix,
    s = "lambda.min",
    type = "response"
  )
)

threshold <- saved$threshold

predicted_label <- ifelse(
  refutes_probability >= threshold,
  "REFUTES",
  "SUPPORTS"
)

actual_label <- dev_data$label

# ------------------------------------------------------------
# 6. Build detailed prediction report
# ------------------------------------------------------------

prediction_report <- data.frame(
  id = dev_data$id,
  claim = dev_data$claim,
  actual_label = actual_label,
  predicted_label = predicted_label,
  refutes_probability = refutes_probability,
  supports_probability = 1 - refutes_probability,
  threshold = threshold,
  stringsAsFactors = FALSE
)

prediction_report$error_type <- ifelse(
  prediction_report$actual_label ==
    prediction_report$predicted_label,
  "CORRECT",
  ifelse(
    prediction_report$actual_label == "REFUTES",
    "FALSE_NEGATIVE_REFUTES",
    "FALSE_POSITIVE_REFUTES"
  )
)

prediction_report$confidence_of_predicted_class <- ifelse(
  prediction_report$predicted_label == "REFUTES",
  prediction_report$refutes_probability,
  prediction_report$supports_probability
)

# ------------------------------------------------------------
# 7. Confusion matrix and classification metrics
# ------------------------------------------------------------

confusion <- table(
  Actual = factor(
    actual_label,
    levels = c("SUPPORTS", "REFUTES")
  ),
  Predicted = factor(
    predicted_label,
    levels = c("SUPPORTS", "REFUTES")
  )
)

calculate_class_metrics <- function(class_name) {
  tp <- confusion[class_name, class_name]
  fp <- sum(confusion[, class_name]) - tp
  fn <- sum(confusion[class_name, ]) - tp

  precision <- if (tp + fp > 0) {
    tp / (tp + fp)
  } else {
    0
  }

  recall <- if (tp + fn > 0) {
    tp / (tp + fn)
  } else {
    0
  }

  f1 <- if (precision + recall > 0) {
    2 * precision * recall / (precision + recall)
  } else {
    0
  }

  data.frame(
    class = class_name,
    precision = precision,
    recall = recall,
    F1 = f1,
    support = sum(confusion[class_name, ])
  )
}

class_metrics <- rbind(
  calculate_class_metrics("SUPPORTS"),
  calculate_class_metrics("REFUTES")
)

accuracy <- sum(diag(confusion)) / sum(confusion)

macro_f1 <- mean(class_metrics$F1)

overall_metrics <- data.frame(
  metric = c("Accuracy", "Macro_F1", "Threshold"),
  value = c(accuracy, macro_f1, threshold)
)

# ------------------------------------------------------------
# 8. Save reports
# ------------------------------------------------------------

write.csv(
  prediction_report,
  file.path(report_dir, "s23_all_predictions.csv"),
  row.names = FALSE
)

write.csv(
  prediction_report[
    prediction_report$error_type != "CORRECT",
  ],
  file.path(report_dir, "s23_misclassified_claims.csv"),
  row.names = FALSE
)

write.csv(
  prediction_report[
    prediction_report$error_type == "FALSE_NEGATIVE_REFUTES",
  ],
  file.path(report_dir, "s23_missed_refutes_claims.csv"),
  row.names = FALSE
)

write.csv(
  prediction_report[
    prediction_report$error_type == "FALSE_POSITIVE_REFUTES",
  ],
  file.path(report_dir, "s23_false_alarm_claims.csv"),
  row.names = FALSE
)

write.csv(
  as.data.frame.matrix(confusion),
  file.path(report_dir, "s23_confusion_matrix.csv")
)

write.csv(
  class_metrics,
  file.path(report_dir, "s23_class_metrics.csv"),
  row.names = FALSE
)

write.csv(
  overall_metrics,
  file.path(report_dir, "s23_overall_metrics.csv"),
  row.names = FALSE
)

# ------------------------------------------------------------
# 9. Summarize common error patterns
# These are descriptive text checks, not causal explanations.
# ------------------------------------------------------------

error_data <- prediction_report[
  prediction_report$error_type != "CORRECT",
]

error_patterns <- data.frame(
  pattern = c(
    "Contains negation",
    "Contains a four-digit number",
    "Contains a date-like expression",
    "Contains a question mark"
  ),
  error_count = c(
    sum(grepl(
      "\\b(not|no|never|neither|nor|false|without)\\b",
      error_data$claim,
      ignore.case = TRUE
    )),
    sum(grepl(
      "\\b[0-9]{4}\\b",
      error_data$claim
    )),
    sum(grepl(
      "\\b(January|February|March|April|May|June|July|August|September|October|November|December)\\b",
      error_data$claim,
      ignore.case = TRUE
    )),
    sum(grepl("\\?", error_data$claim))
  )
)

write.csv(
  error_patterns,
  file.path(report_dir, "s23_descriptive_error_patterns.csv"),
  row.names = FALSE
)

# ------------------------------------------------------------
# 10. Display results
# ------------------------------------------------------------

cat("\n========== CONFUSION MATRIX ==========\n")
print(confusion)

cat("\n========== CLASS METRICS ==========\n")
print(class_metrics)

cat("\n========== OVERALL METRICS ==========\n")
print(overall_metrics)

cat("\n========== ERROR COUNTS ==========\n")
print(table(prediction_report$error_type))

cat("\n========== DESCRIPTIVE ERROR PATTERNS ==========\n")
print(error_patterns)

cat("\nExample misclassified claims:\n")

examples <- head(
  error_data[
    ,
    c(
      "actual_label",
      "predicted_label",
      "refutes_probability",
      "error_type",
      "claim"
    )
  ],
  10
)

print(examples, row.names = FALSE)

cat("\nScript 23 completed successfully.\n")
cat("Reports saved in:", report_dir, "\n")

