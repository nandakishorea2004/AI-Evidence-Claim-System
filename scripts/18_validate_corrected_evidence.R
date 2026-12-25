
library(readr)
library(dplyr)

train_file <- "data/processed/fever_train_normalized_evidence.csv"
dev_file <- "data/processed/fever_dev_normalized_evidence.csv"

train <- read_csv(train_file, show_col_types = FALSE)
dev <- read_csv(dev_file, show_col_types = FALSE)

# 1. Verify row counts and required columns
required_columns <- c(
  "id", "claim", "label", "split",
  "evidence_text", "evidence_status",
  "required_sentences", "found_sentences",
  "evidence_group_complete"
)

cat("\n=== REQUIRED COLUMN CHECK ===\n")
cat("Train missing columns:",
    paste(setdiff(required_columns, names(train)), collapse = ", "),
    "\n")
cat("Dev missing columns:",
    paste(setdiff(required_columns, names(dev)), collapse = ", "),
    "\n")

# 2. Verify dataset sizes and unique IDs
cat("\n=== DATASET INTEGRITY ===\n")
cat("Train rows:", nrow(train), "\n")
cat("Dev rows:", nrow(dev), "\n")
cat("Train unique IDs:", n_distinct(train$id), "\n")
cat("Dev unique IDs:", n_distinct(dev$id), "\n")

# 3. Verify label distributions
cat("\n=== TRAIN LABEL DISTRIBUTION ===\n")
print(train %>% count(label, name = "claims"))

cat("\n=== DEV LABEL DISTRIBUTION ===\n")
print(dev %>% count(label, name = "claims"))

# 4. Check evidence quality
check_evidence <- function(data, split_name) {
  data %>%
    mutate(
      has_text = !is.na(evidence_text) &
        nzchar(trimws(evidence_text)),
      sentence_counts_match =
        !is.na(required_sentences) &
        !is.na(found_sentences) &
        found_sentences == required_sentences
    ) %>%
    group_by(evidence_status) %>%
    summarise(
      split = split_name,
      claims = n(),
      claims_with_text = sum(has_text),
      claims_without_text = sum(!has_text),
      complete_flag_true = sum(
        evidence_group_complete %in% TRUE,
        na.rm = TRUE
      ),
      sentence_counts_match = sum(
        sentence_counts_match,
        na.rm = TRUE
      ),
      .groups = "drop"
    )
}

quality <- bind_rows(
  check_evidence(train, "train"),
  check_evidence(dev, "dev")
)

cat("\n=== EVIDENCE QUALITY CHECK ===\n")
print(quality, n = Inf)

write_csv(
  quality,
  "reports/corrected_evidence_quality_check.csv"
)

# 5. Inspect a few complete examples
cat("\n=== COMPLETE TRAINING EXAMPLES ===\n")
print(
  train %>%
    filter(evidence_status == "complete") %>%
    select(id, label, claim, evidence_text,
           required_sentences, found_sentences) %>%
    head(5),
  width = Inf
)

cat("\nValidation report saved to reports/corrected_evidence_quality_check.csv\n")
