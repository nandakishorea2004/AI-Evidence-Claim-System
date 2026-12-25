
# TruthLens - Evidence Coverage Analysis

library(readr)
library(dplyr)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"

train <- read_csv(
  file.path(project_dir, "data/processed/fever_train_with_evidence.csv"),
  show_col_types = FALSE
)

dev <- read_csv(
  file.path(project_dir, "data/processed/fever_dev_with_evidence.csv"),
  show_col_types = FALSE
)

analyze_coverage <- function(data, dataset_name) {

  cat("\n============================\n")
  cat(dataset_name, "\n")
  cat("============================\n")

  # Evidence status by label
  cat("\nEvidence status by label:\n")
  print(table(data$label, data$evidence_status))

  # Coverage for claims that require evidence
  required <- data %>%
    filter(label != "NOT ENOUGH INFO")

  cat("\nEvidence-required records:", nrow(required), "\n")

  cat("Complete evidence:",
      sum(required$evidence_status == "complete"), "\n")

  cat("Partial evidence:",
      sum(required$evidence_status == "partial"), "\n")

  cat("Partial records with non-empty evidence text:\n")

  partial <- required %>%
    filter(evidence_status == "partial")

  print(
    partial %>%
      summarise(
        partial_records = n(),
        with_evidence_text = sum(
          !is.na(evidence_text) & nzchar(trimws(evidence_text))
        ),
        without_evidence_text = sum(
          is.na(evidence_text) | !nzchar(trimws(evidence_text))
        ),
        mean_required_sentences = mean(required_sentences),
        mean_found_sentences = mean(found_sentences)
      )
  )

  cat("\nPartial evidence examples:\n")

  print(
    partial %>%
      select(
        id, label, claim, evidence_status,
        required_sentences, found_sentences,
        evidence_text, missing_pages, missing_sentences
      ) %>%
      head(5),
    width = Inf
  )
}

analyze_coverage(train, "TRAINING DATA")
analyze_coverage(dev, "DEVELOPMENT DATA")

cat("\nCoverage analysis completed.\n")
