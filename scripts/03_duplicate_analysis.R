
library(jsonlite)
library(dplyr)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"
setwd(project_dir)

# Read the datasets and close file connections safely
read_jsonl <- function(path) {
  con <- file(path, open = "r")
  on.exit(close(con))
  jsonlite::stream_in(con, verbose = FALSE)
}

train <- read_jsonl("data/train.jsonl")
dev <- read_jsonl("data/dev.jsonl")

# Find repeated training claims and count their distinct labels
duplicate_analysis <- train |>
  group_by(claim) |>
  summarise(
    occurrences = n(),
    number_of_labels = n_distinct(label),
    labels = paste(sort(unique(label)), collapse = " | "),
    .groups = "drop"
  ) |>
  filter(occurrences > 1) |>
  arrange(desc(number_of_labels), desc(occurrences))

conflicting_claims <- duplicate_analysis |>
  filter(number_of_labels > 1)

cat("Unique claim texts in training:",
    n_distinct(train$claim), "\n")

cat("Repeated claim texts:",
    nrow(duplicate_analysis), "\n")

cat("Repeated claims with conflicting labels:",
    nrow(conflicting_claims), "\n")

cat("\nExamples of conflicting claims:\n")
print(head(conflicting_claims, 10))

dir.create("reports", showWarnings = FALSE)

write.csv(
  duplicate_analysis,
  "reports/duplicate_claim_analysis.csv",
  row.names = FALSE
)

write.csv(
  conflicting_claims,
  "reports/conflicting_claims.csv",
  row.names = FALSE
)

cat("\nDuplicate analysis completed.\n")
