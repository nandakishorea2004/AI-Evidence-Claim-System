
# ============================================================
# SCRIPT 15: BUILD NORMALIZED EVIDENCE DATASETS
# Project: TruthLens
# Purpose:
#   1. Match FEVER evidence to Wikipedia pages using
#      normalized page titles.
#   2. Retrieve annotated evidence sentences.
#   3. Prefer a complete evidence group when available.
#   4. Otherwise retain the best partially retrieved group.
#   5. Save new datasets without changing the baseline files.
# ============================================================

required_packages <- c("jsonlite", "dplyr", "readr", "stringr")

missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace,
          logical(1), quietly = TRUE)
]

if (length(missing_packages) > 0) {
  stop(
    "Install missing packages first: ",
    paste(missing_packages, collapse = ", ")
  )
}

library(jsonlite)
library(dplyr)
library(readr)
library(stringr)

# ------------------------------------------------------------
# 1. Project paths
# ------------------------------------------------------------

project_dir <- normalizePath(
  getwd(),
  winslash = "/",
  mustWork = TRUE
)

train_file <- file.path(project_dir, "data", "train.jsonl")
dev_file <- file.path(project_dir, "data", "dev.jsonl")
wiki_file <- "D:/TruthLens_Evidence/wiki_evidence.jsonl"

output_dir <- file.path(project_dir, "data", "processed")
report_dir <- file.path(project_dir, "reports")

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(report_dir, recursive = TRUE, showWarnings = FALSE)

if (!file.exists(train_file)) {
  stop("Training file not found: ", train_file)
}
if (!file.exists(dev_file)) {
  stop("Development file not found: ", dev_file)
}
if (!file.exists(wiki_file)) {
  stop("Wikipedia evidence file not found: ", wiki_file)
}

# ------------------------------------------------------------
# 2. Normalize Wikipedia page titles
# ------------------------------------------------------------

normalize_title <- function(x) {
  x <- enc2utf8(as.character(x))
  x <- tolower(x)

  # Standardize underscores and spaces
  x <- str_replace_all(x, "_", " ")
  x <- str_replace_all(x, "\\s+", " ")
  x <- str_trim(x)

  # Remove punctuation and accents for robust matching
  x <- iconv(x, from = "UTF-8", to = "ASCII//TRANSLIT")
  x[is.na(x)] <- ""

  x <- str_replace_all(x, "[^a-z0-9 ]", "")
  x <- str_replace_all(x, "\\s+", " ")
  str_trim(x)
}

# ------------------------------------------------------------
# 3. Read the Wikipedia evidence corpus
# ------------------------------------------------------------

cat("\nReading Wikipedia evidence corpus...\n")

wiki_lines <- readLines(wiki_file, warn = FALSE, encoding = "UTF-8")

wiki_pages <- lapply(wiki_lines, function(line) {
  tryCatch(
    fromJSON(line, simplifyVector = FALSE),
    error = function(e) NULL
  )
})

wiki_pages <- Filter(
  function(page) {
    !is.null(page) &&
      !is.null(page$id) &&
      !is.null(page$lines)
  },
  wiki_pages
)

wiki_pages <- lapply(wiki_pages, function(page) {
  page$lines <- as.character(page$lines)
  page
})

cat("Wikipedia pages loaded:", length(wiki_pages), "\n")

# Build an index from normalized title to page position.
# If multiple pages normalize to the same title, retain all
# candidates and select the one containing the requested sentence.

wiki_index <- new.env(hash = TRUE, parent = emptyenv())

for (i in seq_along(wiki_pages)) {
  key <- normalize_title(wiki_pages[[i]]$id)

  if (nzchar(key)) {
    existing <- wiki_index[[key]]

    if (is.null(existing)) {
      wiki_index[[key]] <- i
    } else {
      wiki_index[[key]] <- c(existing, i)
    }
  }
}

cat("Normalized title index created.\n")

# ------------------------------------------------------------
# 4. Retrieve a specific annotated sentence
# ------------------------------------------------------------

get_sentence <- function(page_position, sentence_id) {
  page_lines <- strsplit(
    wiki_pages[[page_position]]$lines,
    "\n",
    fixed = TRUE
  )[[1]]

  for (line in page_lines) {
    fields <- strsplit(line, "\t", fixed = TRUE)[[1]]

    if (length(fields) >= 2 &&
        identical(as.character(fields[1]),
                  as.character(sentence_id))) {
      return(str_trim(fields[2]))
    }
  }

  return(NA_character_)
}

# ------------------------------------------------------------
# 5. Retrieve the best evidence group for one claim
# ------------------------------------------------------------

retrieve_claim_evidence <- function(record) {
  claim_id <- as.character(record$id)
  claim_text <- as.character(record$claim)
  label <- as.character(record$label)

  evidence_groups <- record$evidence

  # NOT ENOUGH INFO claims generally do not have required
  # evidence groups in FEVER.
  if (is.null(evidence_groups) ||
      length(evidence_groups) == 0 ||
      identical(label, "NOT ENOUGH INFO")) {
    return(data.frame(
      id = claim_id,
      claim = claim_text,
      label = label,
      evidence_text = "",
      evidence_status = "not_required_in_annotation",
      evidence_group_number = NA_integer_,
      required_sentences = 0L,
      found_sentences = 0L,
      evidence_group_complete = NA,
      stringsAsFactors = FALSE
    ))
  }

  candidate_results <- list()

  for (g in seq_along(evidence_groups)) {
    group <- evidence_groups[[g]]

    if (is.null(group) || length(group) == 0) {
      next
    }

    sentence_texts <- character()
    required <- 0L

    for (item in group) {
      if (is.null(item) || length(item) < 4) {
        next
      }

      page_title <- as.character(item[[3]])
      sentence_id <- as.character(item[[4]])
      required <- required + 1L

      key <- normalize_title(page_title)
      positions <- wiki_index[[key]]

      found_text <- NA_character_

      if (!is.null(positions)) {
        for (pos in positions) {
          found_text <- get_sentence(pos, sentence_id)

          if (!is.na(found_text) && nzchar(found_text)) {
            break
          }
        }
      }

      if (!is.na(found_text) && nzchar(found_text)) {
        sentence_texts <- c(sentence_texts, found_text)
      }
    }

    found <- length(sentence_texts)

    candidate_results[[length(candidate_results) + 1L]] <-
      list(
        group_number = as.integer(g),
        required = required,
        found = found,
        text = paste(unique(sentence_texts), collapse = " "),
        complete = required > 0 && found >= required
      )
  }

  if (length(candidate_results) == 0) {
    return(data.frame(
      id = claim_id,
      claim = claim_text,
      label = label,
      evidence_text = "",
      evidence_status = "unavailable",
      evidence_group_number = NA_integer_,
      required_sentences = NA_integer_,
      found_sentences = 0L,
      evidence_group_complete = FALSE,
      stringsAsFactors = FALSE
    ))
  }

  # Prefer complete groups. If no group is complete, choose
  # the group with the highest fraction of sentences found.
  complete_flags <- vapply(
    candidate_results,
    function(x) x$complete,
    logical(1)
  )

  coverage_scores <- vapply(
    candidate_results,
    function(x) {
      if (x$required == 0) return(0)
      x$found / x$required
    },
    numeric(1)
  )

  found_counts <- vapply(
    candidate_results,
    function(x) x$found,
    numeric(1)
  )

  ranking <- order(
    !complete_flags,
    -coverage_scores,
    -found_counts
  )

  best <- candidate_results[[ranking[1]]]

  status <- if (best$complete) {
    "complete"
  } else if (best$found > 0) {
    "partial"
  } else {
    "unavailable"
  }

  data.frame(
    id = claim_id,
    claim = claim_text,
    label = label,
    evidence_text = best$text,
    evidence_status = status,
    evidence_group_number = best$group_number,
    required_sentences = as.integer(best$required),
    found_sentences = as.integer(best$found),
    evidence_group_complete = best$complete,
    stringsAsFactors = FALSE
  )
}

# ------------------------------------------------------------
# 6. Process each FEVER split
# ------------------------------------------------------------

process_split <- function(input_file, split_name, output_file) {
  cat("\nProcessing", split_name, "dataset...\n")

  records <- stream_in(
    file(input_file, open = "r", encoding = "UTF-8"),
    verbose = FALSE
  )

  cat("Input claims:", nrow(records), "\n")

  results <- vector("list", nrow(records))

  for (i in seq_len(nrow(records))) {
    if (i %% 10000 == 0) {
      cat("Processed", i, "of", nrow(records), "claims\n")
    }

    record <- as.list(records[i, , drop = FALSE])

    # Convert nested JSON evidence into its original list form.
    # stream_in may simplify nested values differently, so
    # use a direct JSON read for the corresponding record.
    results[[i]] <- tryCatch(
      retrieve_claim_evidence(record),
      error = function(e) {
        data.frame(
          id = as.character(record$id),
          claim = as.character(record$claim),
          label = as.character(record$label),
          evidence_text = "",
          evidence_status = "retrieval_error",
          evidence_group_number = NA_integer_,
          required_sentences = NA_integer_,
          found_sentences = 0L,
          evidence_group_complete = FALSE,
          stringsAsFactors = FALSE
        )
      }
    )
  }

  output <- bind_rows(results)
  output$split <- split_name

  write_csv(output, output_file, na = "")

  cat("Saved:", output_file, "\n")
  output
}

# ------------------------------------------------------------
# 7. Build the datasets
# ------------------------------------------------------------

train_output <- process_split(
  train_file,
  "train",
  file.path(output_dir, "fever_train_normalized_evidence.csv")
)

dev_output <- process_split(
  dev_file,
  "dev",
  file.path(output_dir, "fever_dev_normalized_evidence.csv")
)

# ------------------------------------------------------------
# 8. Summarize retrieval status
# ------------------------------------------------------------

all_output <- bind_rows(train_output, dev_output)

summary_table <- all_output %>%
  group_by(split, label, evidence_status) %>%
  summarise(claims = n(), .groups = "drop") %>%
  group_by(split) %>%
  mutate(
    split_total = sum(claims),
    percentage = round(100 * claims / split_total, 2)
  ) %>%
  ungroup()

write_csv(
  summary_table,
  file.path(report_dir, "normalized_evidence_dataset_summary.csv")
)

cat("\n=== NORMALIZED EVIDENCE DATASET SUMMARY ===\n")
print(summary_table, n = Inf)

cat("\n=== DATASET INTEGRITY CHECK ===\n")
cat("Training rows:", nrow(train_output), "\n")
cat("Development rows:", nrow(dev_output), "\n")
cat("Training duplicate IDs:", sum(duplicated(train_output$id)), "\n")
cat("Development duplicate IDs:", sum(duplicated(dev_output$id)), "\n")

cat("\nScript 15 completed.\n")
