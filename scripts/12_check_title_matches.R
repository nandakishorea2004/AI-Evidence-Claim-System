
# TruthLens - Verify Wikipedia Title Matches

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

normalize_page <- function(x) {
  x <- stri_trans_nfc(x)
  x <- stri_trans_general(x, "Latin-ASCII")
  tolower(gsub("[^a-zA-Z0-9]", "", x))
}

cat("Reading Wikipedia page titles...\n")

wiki_lines <- readLines(
  wiki_path,
  warn = FALSE,
  encoding = "UTF-8"
)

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

# Build normalized title index
wiki_index <- split(wiki_ids, normalize_page(wiki_ids))

# Collect page titles that failed during retrieval
missing <- bind_rows(train, dev) %>%
  filter(evidence_status == "partial") %>%
  filter(!is.na(missing_pages), nzchar(missing_pages)) %>%
  select(id, claim, missing_pages) %>%
  distinct()

missing <- missing %>%
  mutate(
    normalized_title = normalize_page(missing_pages),
    exact_match = missing_pages %in% wiki_ids,
    candidate_count = vapply(
      normalized_title,
      function(key) {
        candidates <- wiki_index[[key]]
        if (is.null(candidates)) 0L else length(candidates)
      },
      integer(1)
    ),
    candidate_titles = vapply(
      normalized_title,
      function(key) {
        candidates <- wiki_index[[key]]
        if (is.null(candidates)) {
          ""
        } else {
          paste(candidates, collapse = " | ")
        }
      },
      character(1)
    )
  )

cat("\n=== TITLE MATCH SUMMARY ===\n")
cat("Missing-page records:", nrow(missing), "\n")
cat("Exact matches:", sum(missing$exact_match), "\n")
cat("One unique normalized candidate:",
    sum(missing$candidate_count == 1), "\n")
cat("Multiple normalized candidates:",
    sum(missing$candidate_count > 1), "\n")
cat("No normalized candidate:",
    sum(missing$candidate_count == 0), "\n")

cat("\n=== UNIQUE CANDIDATE EXAMPLES ===\n")
print(
  missing %>%
    filter(candidate_count == 1) %>%
    select(missing_pages, candidate_titles, claim) %>%
    head(15),
  width = Inf
)

cat("\n=== NO-CANDIDATE EXAMPLES ===\n")
print(
  missing %>%
    filter(candidate_count == 0) %>%
    select(missing_pages, claim) %>%
    head(15),
  width = Inf
)

cat("\n=== MULTIPLE-CANDIDATE EXAMPLES ===\n")
print(
  missing %>%
    filter(candidate_count > 1) %>%
    select(missing_pages, candidate_titles) %>%
    head(10),
  width = Inf
)

# Save full diagnostic results
write_csv(
  missing,
  file.path(project_dir, "reports/title_match_diagnostics.csv")
)

cat("\nFull report saved to reports/title_match_diagnostics.csv\n")
