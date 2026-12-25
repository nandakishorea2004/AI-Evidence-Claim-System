
library(jsonlite)
library(dplyr)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"
setwd(project_dir)

# Read the existing datasets
train <- jsonlite::stream_in(
  file("data/train.jsonl", open = "r"),
  verbose = FALSE
)

dev <- jsonlite::stream_in(
  file("data/dev.jsonl", open = "r"),
  verbose = FALSE
)

# 1. Empty or whitespace-only claims
cat("Empty training claims:",
    sum(is.na(train$claim) | trimws(train$claim) == ""), "\n")

cat("Empty development claims:",
    sum(is.na(dev$claim) | trimws(dev$claim) == ""), "\n")

# 2. Duplicate claim text
cat("Repeated training claim text:",
    sum(duplicated(train$claim)), "\n")

cat("Repeated development claim text:",
    sum(duplicated(dev$claim)), "\n")

# 3. Check ID overlap across splits
cat("IDs shared between splits:",
    sum(train$id %in% dev$id), "\n")

# 4. Evidence availability by label
evidence_summary <- data.frame(
  label = train$label,
  evidence_present = !vapply(
    train$evidence,
    is.null,
    logical(1)
  )
) |>
  group_by(label) |>
  summarise(
    records = n(),
    evidence_field_present = sum(evidence_present),
    .groups = "drop"
  )

print(evidence_summary)

# 5. Save a data-quality report
dir.create("reports", showWarnings = FALSE)

write.csv(
  evidence_summary,
  "reports/evidence_summary.csv",
  row.names = FALSE
)

cat("\nData-quality checks completed.\n")
