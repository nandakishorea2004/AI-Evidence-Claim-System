
# TruthLens - Diagnose Missing Evidence Pages

library(readr)
library(dplyr)
library(jsonlite)
library(stringi)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"

train <- read_csv(
  file.path(project_dir, "data/processed/fever_train_with_evidence.csv"),
  show_col_types = FALSE
)

dev <- read_csv(
  file.path(project_dir, "data/processed/fever_dev_with_evidence.csv"),
  show_col_types = FALSE
)

wiki_path <- "D:/TruthLens_Evidence/wiki_evidence.jsonl"

# Gather distinct missing page names from both datasets
missing_pages <- bind_rows(train, dev) %>%
  filter(evidence_status == "partial") %>%
  filter(!is.na(missing_pages), nzchar(missing_pages)) %>%
  select(id, label, claim, missing_pages) %>%
  distinct()

# Read the page IDs available in the extracted corpus
cat("Reading available Wikipedia page IDs...\n")

wiki_lines <- readLines(wiki_path, warn = FALSE, encoding = "UTF-8")

wiki_ids <- character(length(wiki_lines))

for (i in seq_along(wiki_lines)) {
  record <- tryCatch(
    fromJSON(wiki_lines[i], simplifyVector = FALSE),
    error = function(e) NULL
  )

  if (!is.null(record$id)) {
    wiki_ids[i] <- as.character(record$id)
  }
}

wiki_ids <- unique(wiki_ids[nzchar(wiki_ids)])

cat("Unique Wikipedia pages:", length(wiki_ids), "\n")

# Compare names with Unicode normalization
normalize_page <- function(x) {
  x <- stri_trans_nfc(x)
  x <- stri_trans_general(x, "Latin-ASCII")
  tolower(gsub("[^a-zA-Z0-9]", "", x))
}

wiki_normalized <- normalize_page(wiki_ids)

missing_pages <- missing_pages %>%
  mutate(
    page_normalized = normalize_page(missing_pages),
    exact_match = missing_pages %in% wiki_ids,
    normalized_match = page_normalized %in% wiki_normalized
  )

cat("\n=== MISSING PAGE DIAGNOSIS ===\n")

cat("Partial records:", nrow(missing_pages), "\n")
cat("Exact page matches:", sum(missing_pages$exact_match), "\n")
cat(
  "Matches after normalization:",
  sum(!missing_pages$exact_match & missing_pages$normalized_match),
  "\n"
)
cat(
  "No exact or normalized match:",
  sum(!missing_pages$exact_match & !missing_pages$normalized_match),
  "\n"
)

cat("\nExamples with normalized matches:\n")

print(
  missing_pages %>%
    filter(!exact_match, normalized_match) %>%
    select(id, claim, missing_pages) %>%
    head(15),
  width = Inf
)

cat("\nExamples with no match:\n")

print(
  missing_pages %>%
    filter(!exact_match, !normalized_match) %>%
    select(id, claim, missing_pages) %>%
    head(15),
  width = Inf
)

cat("\nDiagnosis complete.\n")
