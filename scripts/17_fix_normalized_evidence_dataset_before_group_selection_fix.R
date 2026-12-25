
# ============================================================
# SCRIPT 17: CORRECTED NORMALIZED EVIDENCE RETRIEVAL
# ============================================================

library(jsonlite)
library(readr)
library(dplyr)
library(stringr)

train_file <- "data/train.jsonl"
dev_file <- "data/dev.jsonl"
wiki_file <- "D:/TruthLens_Evidence/wiki_evidence.jsonl"

output_dir <- "data/processed"
report_dir <- "reports"

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(report_dir, recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------
# 1. Normalize titles consistently
# ------------------------------------------------------------

normalize_title <- function(x) {
  x <- tolower(enc2utf8(as.character(x)))
  x <- str_replace_all(x, "_", " ")
  x <- str_replace_all(x, "\\s+", " ")
  x <- str_trim(x)

  x <- iconv(x, from = "UTF-8", to = "ASCII//TRANSLIT")
  x[is.na(x)] <- ""

  x <- str_replace_all(x, "[^a-z0-9 ]", "")
  str_trim(str_replace_all(x, "\\s+", " "))
}

# ------------------------------------------------------------
# 2. Load Wikipedia pages and cache sentence text by ID
# ------------------------------------------------------------

cat("Loading Wikipedia evidence corpus...\n")

wiki_lines <- readLines(wiki_file, warn = FALSE, encoding = "UTF-8")

wiki_pages <- lapply(wiki_lines, function(line) {
  tryCatch(
    fromJSON(line, simplifyVector = FALSE),
    error = function(e) NULL
  )
})

wiki_pages <- Filter(
  function(x) {
    !is.null(x$id) && !is.null(x$lines)
  },
  wiki_pages
)

page_cache <- vector("list", length(wiki_pages))
names(page_cache) <- vapply(
  wiki_pages,
  function(x) as.character(x$id),
  character(1)
)

for (i in seq_along(wiki_pages)) {
  lines <- strsplit(
    as.character(wiki_pages[[i]]$lines),
    "\n",
    fixed = TRUE
  )[[1]]

  sentence_map <- list()

  for (line in lines) {
    fields <- strsplit(line, "\t", fixed = TRUE)[[1]]

    if (length(fields) >= 2) {
      sid <- fields[1]
      sentence <- str_trim(fields[2])

      if (nzchar(sid) && nzchar(sentence)) {
        sentence_map[[sid]] <- sentence
      }
    }
  }

  page_cache[[i]] <- sentence_map
}

cat("Wikipedia pages loaded:", length(wiki_pages), "\n")


# ------------------------------------------------------------
# 2. Build exact and normalized Wikipedia title indexes
# ------------------------------------------------------------

# Exact page ID -> page position
exact_title_index <- new.env(hash = TRUE, parent = emptyenv())

# Normalized title -> all matching page positions
title_index <- new.env(hash = TRUE, parent = emptyenv())

for (i in seq_along(wiki_pages)) {

  page_id <- as.character(wiki_pages[[i]]$id)

  # Exact page ID index
  if (!is.null(page_id) && !is.na(page_id) && nzchar(page_id)) {
    exact_title_index[[page_id]] <- i
  }

  # Normalized fallback index
  key <- normalize_title(page_id)

  if (nzchar(key)) {
    old <- title_index[[key]]

    if (is.null(old)) {
      title_index[[key]] <- i
    } else {
      title_index[[key]] <- c(old, i)
    }
  }
}

# ------------------------------------------------------------
# 3. Retrieve using exact page ID first
# ------------------------------------------------------------

retrieve_sentence <- function(title, sentence_id) {

  title <- as.character(title)
  sid <- as.character(sentence_id)

  if (is.na(title) || !nzchar(title) ||
      is.na(sid) || !nzchar(sid)) {
    return(NA_character_)
  }

  # First: exact original Wikipedia page ID
  position <- exact_title_index[[title]]

  # Second: normalized fallback only if unambiguous
  if (is.null(position)) {

    key <- normalize_title(title)
    positions <- title_index[[key]]

    if (is.null(positions) || length(positions) != 1L) {
      return(NA_character_)
    }

    position <- positions
  }

  sentence <- page_cache[[position]][[sid]]

  if (is.null(sentence) || is.na(sentence) || !nzchar(sentence)) {
    return(NA_character_)
  }

  sentence
}

# ------------------------------------------------------------
# 4. Process one original FEVER JSON record
# ------------------------------------------------------------

process_record <- function(record, split_name) {
  id <- as.character(record$id)
  claim <- as.character(record$claim)
  label <- as.character(record$label)

  empty_result <- function(status) {
    data.frame(
      id = id,
      claim = claim,
      label = label,
      split = split_name,
      evidence_text = "",
      evidence_status = status,
      evidence_group_number = NA_integer_,
      required_sentences = 0L,
      found_sentences = 0L,
      evidence_group_complete = NA,
      stringsAsFactors = FALSE
    )
  }

  if (identical(label, "NOT ENOUGH INFO")) {
    return(empty_result("not_required_in_annotation"))
  }

  groups <- record$evidence

  if (is.null(groups) || length(groups) == 0) {
    return(empty_result("unavailable"))
  }

  candidates <- list()

  for (g in seq_along(groups)) {
    group <- groups[[g]]

    if (is.null(group) || length(group) == 0) {
      next
    }

    sentences <- character()
    required <- 0L
    retrieved <- 0L

    for (item in group) {
      # FEVER evidence item:
      # [annotator_id, evidence_id, page_title, sentence_id]
      if (is.null(item) || length(item) < 4) {
        next
      }

      required <- required + 1L

      sentence <- retrieve_sentence(
        as.character(item[[3]]),
        as.character(item[[4]])
      )

      if (!is.na(sentence) && nzchar(sentence)) {
          retrieved <- retrieved + 1L
          sentences <- c(sentences, sentence)
      }
    }

    if (required > 0) {

  # Count successful evidence-item retrievals.
  found <- retrieved

  # Deduplicate sentence text only for final evidence output.
  unique_sentences <- unique(sentences)

        candidates[[length(candidates) + 1L]] <- list(
        group_number = g,
        required = required,
        found = found,
        sentences = unique_sentences,
        complete = found >= required
      )
    }
  }

  if (length(candidates) == 0) {
    return(empty_result("unavailable"))
  }

  complete <- vapply(
    candidates, function(x) x$complete, logical(1)
  )

  coverage <- vapply(
    candidates,
    function(x) x$found / x$required,
    numeric(1)
  )

  found <- vapply(
    candidates, function(x) x$found, numeric(1)
  )

  best_index <- order(!complete, -coverage, -found)[1]
  best <- candidates[[best_index]]

  status <- if (best$complete) {
    "complete"
  } else if (best$found > 0) {
    "partial"
  } else {
    "unavailable"
  }

  data.frame(
    id = id,
    claim = claim,
    label = label,
    split = split_name,
    evidence_text = paste(best$sentences, collapse = " "),
    evidence_status = status,
    evidence_group_number = as.integer(best$group_number),
    required_sentences = as.integer(best$required),
    found_sentences = as.integer(best$found),
    evidence_group_complete = best$complete,
    stringsAsFactors = FALSE
  )
}

# ------------------------------------------------------------
# 5. Read JSONL one line at a time, preserving nested lists
# ------------------------------------------------------------

process_file <- function(input_file, split_name, output_file) {
  cat("\nProcessing", split_name, "...\n")

  con <- file(input_file, open = "r", encoding = "UTF-8")
  on.exit(close(con), add = TRUE)

  output <- list()
  count <- 0L

  repeat {
    lines <- readLines(con, n = 1L, warn = FALSE)

    if (length(lines) == 0) {
      break
    }

    record <- fromJSON(lines, simplifyVector = FALSE)

    count <- count + 1L

    output[[count]] <- process_record(record, split_name)

    if (count %% 10000 == 0) {
      cat("Processed", count, "records\n")
    }
  }

  result <- bind_rows(output)

  write_csv(result, output_file, na = "")

  cat("Saved:", output_file, "\n")
  result
}

# ------------------------------------------------------------
# 6. Create corrected datasets
# ------------------------------------------------------------

train_result <- process_file(
  train_file,
  "train",
  file.path(output_dir, "fever_train_normalized_evidence.csv")
)

dev_result <- process_file(
  dev_file,
  "dev",
  file.path(output_dir, "fever_dev_normalized_evidence.csv")
)

# ------------------------------------------------------------
# 7. Save summary and verify row counts
# ------------------------------------------------------------

all_results <- bind_rows(train_result, dev_result)

summary_result <- all_results %>%
  count(split, label, evidence_status, name = "claims") %>%
  group_by(split) %>%
  mutate(
    split_total = sum(claims),
    percentage = round(100 * claims / split_total, 2)
  ) %>%
  ungroup()

write_csv(
  summary_result,
  file.path(report_dir, "normalized_evidence_dataset_summary.csv")
)

cat("\n=== CORRECTED EVIDENCE SUMMARY ===\n")
print(summary_result, n = Inf)

cat("\n=== INTEGRITY CHECK ===\n")
cat("Train rows:", nrow(train_result), "\n")
cat("Dev rows:", nrow(dev_result), "\n")
cat("Train duplicate IDs:", sum(duplicated(train_result$id)), "\n")
cat("Dev duplicate IDs:", sum(duplicated(dev_result$id)), "\n")

cat("\nScript 17 completed.\n")
