
# TruthLens - Test Normalized Evidence Retrieval

library(readr)
library(dplyr)
library(jsonlite)
library(stringi)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"

wiki_path <- "D:/TruthLens_Evidence/wiki_evidence.jsonl"

train_path <- file.path(project_dir, "data/train.jsonl")
dev_path <- file.path(project_dir, "data/dev.jsonl")

normalize_page <- function(x) {
  x <- stri_trans_nfc(x)
  x <- stri_trans_general(x, "Latin-ASCII")
  tolower(gsub("[^a-zA-Z0-9]", "", x))
}

cat("Loading Wikipedia pages...\n")

wiki_lines <- readLines(wiki_path, warn = FALSE, encoding = "UTF-8")

wiki_pages <- list()
wiki_index <- list()

for (line in wiki_lines) {
  page <- tryCatch(
    fromJSON(line, simplifyVector = FALSE),
    error = function(e) NULL
  )

  if (is.null(page$id) || is.null(page$lines)) next

  page_id <- as.character(page$id)
  wiki_pages[[page_id]] <- page
  key <- normalize_page(page_id)

  if (is.null(wiki_index[[key]])) {
    wiki_index[[key]] <- page_id
  } else {
    wiki_index[[key]] <- c(wiki_index[[key]], page_id)
  }
}

cat("Indexed pages:", length(wiki_pages), "\n")

# Read original FEVER JSONL without flattening nested evidence
read_jsonl <- function(path) {
  lines <- readLines(path, warn = FALSE, encoding = "UTF-8")
  lapply(lines, function(line) {
    fromJSON(line, simplifyVector = FALSE)
  })
}

train <- read_jsonl(train_path)
dev <- read_jsonl(dev_path)

# Parse sentence ID and text from a Wikipedia page
get_sentence <- function(page, sentence_id) {
  page_lines <- strsplit(
    as.character(page$lines),
    "\n",
    fixed = TRUE
  )[[1]]

  for (sentence_line in page_lines) {
    fields <- strsplit(sentence_line, "\t", fixed = TRUE)[[1]]

    if (length(fields) >= 2 && fields[1] == as.character(sentence_id)) {
      return(fields[2])
    }
  }

  NA_character_
}

test_split <- function(records, split_name) {
  results <- list()
  result_index <- 0L

  for (record in records) {
    if (record$label == "NOT ENOUGH INFO") next

    groups <- record$evidence
    if (is.null(groups) || length(groups) == 0) next

    for (g in seq_along(groups)) {
      group <- groups[[g]]
      found <- 0L
      required <- length(group)

      for (item in group) {
        if (length(item) < 4 || is.null(item[[3]]) ||
            is.null(item[[4]])) next

        title <- as.character(item[[3]])
        sentence_id <- as.character(item[[4]])
        key <- normalize_page(title)
        candidates <- wiki_index[[key]]

        if (is.null(candidates) || length(candidates) != 1) next

        page <- wiki_pages[[candidates[1]]]
        sentence <- get_sentence(page, sentence_id)

        if (!is.na(sentence) && nzchar(sentence)) {
          found <- found + 1L
        }
      }

      result_index <- result_index + 1L
      results[[result_index]] <- data.frame(
        split = split_name,
        id = as.character(record$id),
        label = as.character(record$label),
        required_sentences = required,
        found_sentences = found,
        group_complete = found == required
      )
    }
  }

  bind_rows(results)
}

cat("\nTesting training evidence annotations...\n")
train_results <- test_split(train, "train")

cat("Testing development evidence annotations...\n")
dev_results <- test_split(dev, "dev")

results <- bind_rows(train_results, dev_results)

cat("\n=== NORMALIZED RETRIEVAL RESULTS ===\n")

print(
  results %>%
    group_by(split, group_complete) %>%
    summarise(groups = n(), .groups = "drop")
)

write_csv(
  results,
  file.path(project_dir, "reports/normalized_retrieval_test.csv")
)

cat("\nReport saved: reports/normalized_retrieval_test.csv\n")
cat("Test completed. Original datasets were not changed.\n")
