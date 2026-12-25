
library(jsonlite)
library(dplyr)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"
setwd(project_dir)

read_jsonl <- function(path) {
  con <- file(path, open = "r")
  on.exit(close(con))
  jsonlite::stream_in(con, verbose = FALSE)
}

train <- read_jsonl("data/train.jsonl")
dev <- read_jsonl("data/dev.jsonl")

# Find claim text shared between the two splits
shared_claims <- intersect(
  unique(train$claim),
  unique(dev$claim)
)

cat("Unique training claims:", n_distinct(train$claim), "\n")
cat("Unique development claims:", n_distinct(dev$claim), "\n")
cat("Claim texts appearing in both splits:",
    length(shared_claims), "\n")

# Examine whether shared wording has different labels
if (length(shared_claims) > 0) {
  shared_details <- bind_rows(
    train |> select(claim, label) |> mutate(split = "train"),
    dev |> select(claim, label) |> mutate(split = "dev")
  ) |>
    filter(claim %in% shared_claims) |>
    group_by(claim) |>
    summarise(
      train_labels = paste(
        sort(unique(label[split == "train"])),
        collapse = " | "
      ),
      dev_labels = paste(
        sort(unique(label[split == "dev"])),
        collapse = " | "
      ),
      conflicting_across_splits =
        length(unique(label)) > 1,
      .groups = "drop"
    )

  cat("Shared claims with different labels:",
      sum(shared_details$conflicting_across_splits), "\n")

  write.csv(
    shared_details,
    "reports/shared_claims_across_splits.csv",
    row.names = FALSE
  )
}

cat("Split-overlap check completed.\n")
