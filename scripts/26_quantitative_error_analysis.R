data <- read.csv(
  "reports/s24_repro_claim_evidence_examples.csv",
  stringsAsFactors = FALSE
)

# Confidence assigned to the predicted class
data$evidence_confidence <- ifelse(
  data$evidence_model_prediction == "REFUTES",
  data$evidence_model_refutes_score,
  1 - data$evidence_model_refutes_score
)

data$evidence_length <- nchar(data$evidence_text)

# 1. Error category counts
category_counts <- as.data.frame(
  table(data$comparison)
)
names(category_counts) <- c("category", "count")

# 2. Error categories by actual class
label_breakdown <- as.data.frame(
  xtabs(~ comparison + actual_label, data)
)
names(label_breakdown) <- c(
  "category", "actual_label", "count"
)

# 3. Confidence and evidence length by category
confidence_summary <- aggregate(
  cbind(evidence_confidence, evidence_length) ~ comparison,
  data = data,
  FUN = mean
)

# 4. Correct vs incorrect confidence
data$evidence_correctness <- ifelse(
  data$evidence_model_correct,
  "Correct",
  "Incorrect"
)

correctness_summary <- aggregate(
  cbind(evidence_confidence, evidence_length) ~ evidence_correctness,
  data = data,
  FUN = mean
)

cat("\n========== CATEGORY COUNTS ==========\n")
print(category_counts)

cat("\n========== CATEGORY BY ACTUAL LABEL ==========\n")
print(label_breakdown)

cat("\n========== CATEGORY CONFIDENCE AND EVIDENCE LENGTH ==========\n")
print(confidence_summary)

cat("\n========== CORRECT VS INCORRECT ==========\n")
print(correctness_summary)

write.csv(category_counts,
  "reports/s24_repro_error_category_counts.csv",
  row.names = FALSE
)

write.csv(label_breakdown,
  "reports/s24_repro_error_label_breakdown.csv",
  row.names = FALSE
)

write.csv(confidence_summary,
  "reports/s24_repro_error_confidence_summary.csv",
  row.names = FALSE
)

write.csv(correctness_summary,
  "reports/s24_repro_error_correctness_summary.csv",
  row.names = FALSE
)

cat("\nQUANTITATIVE ERROR ANALYSIS COMPLETED\n")
