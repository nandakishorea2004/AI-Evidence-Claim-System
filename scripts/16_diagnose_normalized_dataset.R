
library(readr)
library(dplyr)

train_file <- "data/processed/fever_train_normalized_evidence.csv"
dev_file <- "data/processed/fever_dev_normalized_evidence.csv"

train <- read_csv(train_file, show_col_types = FALSE)
dev <- read_csv(dev_file, show_col_types = FALSE)

cat("\n=== TRAINING EVIDENCE STATUS ===\n")
print(train %>% count(label, evidence_status))

cat("\n=== DEVELOPMENT EVIDENCE STATUS ===\n")
print(dev %>% count(label, evidence_status))

cat("\n=== TRAINING SAMPLE ===\n")
print(
  train %>%
    filter(evidence_status != "not_required_in_annotation") %>%
    select(id, label, claim, evidence_status,
           evidence_text, required_sentences,
           found_sentences) %>%
    head(5),
  width = Inf
)

cat("\n=== NON-EMPTY EVIDENCE COUNTS ===\n")
cat("Training rows with evidence text:",
    sum(!is.na(train$evidence_text) &
        nzchar(trimws(train$evidence_text))), "\n")

cat("Development rows with evidence text:",
    sum(!is.na(dev$evidence_text) &
        nzchar(trimws(dev$evidence_text))), "\n")
