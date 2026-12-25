data <- read.csv(
  "reports/s24_repro_claim_evidence_examples.csv",
  stringsAsFactors = FALSE
)

cat("\n========== ERROR ANALYSIS ==========\n")
cat("Total examples:", nrow(data), "\n\n")

cat("CATEGORY COUNTS:\n")
print(table(data$comparison))

categories <- c(
  "Both correct",
  "Both incorrect",
  "Claim-only model only correct",
  "Evidence model only correct"
)

for (category in categories) {

  subset_data <- data[data$comparison == category, ]

  cat("\n========================================\n")
  cat("CATEGORY:", category, "\n")
  cat("TOTAL:", nrow(subset_data), "\n")
  cat("========================================\n")

  examples <- head(subset_data, 5)

  for (i in seq_len(nrow(examples))) {

    cat("\nExample", i, "\n")
    cat("Claim:", substr(examples$claim[i], 1, 300), "\n")
    cat("Actual:", examples$actual_label[i], "\n")
    cat("Claim-only:", examples$claim_only_prediction[i], "\n")
    cat("Evidence model:", examples$evidence_model_prediction[i], "\n")
    cat("Evidence:", substr(examples$evidence_text[i], 1, 400), "\n")
  }
}

cat("\nERROR ANALYSIS COMPLETED\n")
