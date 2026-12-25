
library(jsonlite)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"
wiki_path <- "D:/TruthLens_Evidence/wiki_evidence.jsonl"

dir.create(file.path(project_dir, "data", "processed"),
           recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(project_dir, "reports"),
           recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------
# 1. Index Wikipedia pages and their sentence IDs
# ------------------------------------------------------------

cat("Indexing Wikipedia evidence pages...\n")

wiki_index <- new.env(hash = TRUE, parent = emptyenv())

wiki_con <- file(wiki_path, open = "r", encoding = "UTF-8")

repeat {
  batch <- readLines(wiki_con, n = 100, warn = FALSE)
  if (length(batch) == 0) break

  for (line in batch) {
    if (!nzchar(trimws(line))) next

    page <- tryCatch(
      fromJSON(line, simplifyVector = FALSE),
      error = function(e) NULL
    )

    if (is.null(page) || is.null(page$id) ||
        is.null(page$lines)) next

    page_id <- as.character(page$id)
    page_lines <- strsplit(
      as.character(page$lines), "\n", fixed = TRUE
    )[[1]]

    sentence_index <- new.env(hash = TRUE, parent = emptyenv())

    for (sentence_line in page_lines) {
      if (!nzchar(trimws(sentence_line))) next

      # FEVER wiki lines use tab-separated fields:
      # sentence ID, sentence text, optional entity annotations.
      fields <- strsplit(sentence_line, "\t", fixed = TRUE)[[1]]

      if (length(fields) < 2) next

      sentence_id <- trimws(fields[1])
      sentence_text <- trimws(fields[2])

      if (!grepl("^[0-9]+$", sentence_id)) next
      if (!nzchar(sentence_text)) next

      assign(sentence_id, sentence_text, envir = sentence_index)
    }

    assign(page_id, sentence_index, envir = wiki_index)
  }
}

close(wiki_con)

cat("Wikipedia page index created.\n")

# ------------------------------------------------------------
# 2. Read FEVER records without flattening nested evidence
# ------------------------------------------------------------

read_jsonl_records <- function(path) {
  con <- file(path, open = "r", encoding = "UTF-8")
  on.exit(close(con))

  records <- list()

  repeat {
    batch <- readLines(con, n = 500, warn = FALSE)
    if (length(batch) == 0) break

    for (line in batch) {
      if (!nzchar(trimws(line))) next

      item <- tryCatch(
        fromJSON(line, simplifyVector = FALSE),
        error = function(e) NULL
      )

      if (!is.null(item)) records[[length(records) + 1L]] <- item
    }
  }

  records
}

# ------------------------------------------------------------
# 3. Retrieve the best annotated evidence group
# ------------------------------------------------------------

process_records <- function(records, split_name) {
  results <- vector("list", length(records))

  for (i in seq_along(records)) {
    rec <- records[[i]]

    if (i %% 5000 == 0) {
      cat(split_name, "records processed:", i, "\n")
    }

    evidence_groups <- rec$evidence
    if (is.null(evidence_groups)) evidence_groups <- list()

    group_results <- list()

    for (g in seq_along(evidence_groups)) {
      group <- evidence_groups[[g]]
      if (is.null(group)) next

      sentences <- character()
      required <- 0L
      found <- 0L
      missing_pages <- character()
      missing_sentences <- character()

      for (item in group) {
        if (is.null(item) || length(item) < 4) next

        title <- item[[3]]
        sid <- item[[4]]

        # NEI annotations often contain null evidence fields.
        if (is.null(title) || is.null(sid) ||
            length(title) == 0 || length(sid) == 0) next

        title <- as.character(title)
        sid <- as.character(sid)

        if (is.na(title) || is.na(sid) ||
            !nzchar(title) || !nzchar(sid)) next

        required <- required + 1L

        if (exists(title, envir = wiki_index, inherits = FALSE)) {
          page_env <- get(title, envir = wiki_index)

          if (exists(sid, envir = page_env, inherits = FALSE)) {
            sentence_text <- get(sid, envir = page_env)
            sentences <- c(sentences, sentence_text)
            found <- found + 1L
          } else {
            missing_sentences <- c(
              missing_sentences, paste0(title, ":", sid)
            )
          }
        } else {
          missing_pages <- c(missing_pages, title)
        }
      }

      # Ignore placeholder-only groups, such as NEI annotations.
      if (required > 0) {
        group_results[[length(group_results) + 1L]] <- list(
          group_number = g,
          required = required,
          found = found,
          text = paste(unique(sentences), collapse = " "),
          complete = found == required,
          missing_pages = unique(missing_pages),
          missing_sentences = unique(missing_sentences)
        )
      }
    }

    # Prefer a complete evidence group. Otherwise, retain the
    # group with the greatest sentence coverage for diagnostics.
    chosen <- NULL

    if (length(group_results) > 0) {
      complete_groups <- which(vapply(
        group_results, function(x) x$complete, logical(1)
      ))

      if (length(complete_groups) > 0) {
        chosen <- group_results[[complete_groups[1]]]
      } else {
        coverage <- vapply(
          group_results,
          function(x) x$found / max(x$required, 1),
          numeric(1)
        )
        chosen <- group_results[[which.max(coverage)]]
      }
    }

    label <- as.character(rec$label)

    if (is.null(chosen)) {
      evidence_text <- ""
      required <- 0L
      found <- 0L
      complete <- NA
      group_number <- NA_integer_
      missing_pages <- ""
      missing_sentences <- ""
      status <- if (identical(label, "NOT ENOUGH INFO")) {
        "not_required_in_annotation"
      } else {
        "no_usable_annotated_evidence"
      }
    } else {
      evidence_text <- chosen$text
      required <- chosen$required
      found <- chosen$found
      complete <- chosen$complete
      group_number <- chosen$group_number
      missing_pages <- paste(chosen$missing_pages, collapse = ";")
      missing_sentences <- paste(
        chosen$missing_sentences, collapse = ";"
      )
      status <- if (complete) "complete" else "partial"
    }

    results[[i]] <- data.frame(
      id = as.character(rec$id),
      claim = as.character(rec$claim),
      label = label,
      split = split_name,
      evidence_text = evidence_text,
      evidence_status = status,
      evidence_group_number = group_number,
      required_sentences = required,
      found_sentences = found,
      evidence_group_complete = complete,
      missing_pages = missing_pages,
      missing_sentences = missing_sentences,
      stringsAsFactors = FALSE
    )
  }

  do.call(rbind, results)
}

# ------------------------------------------------------------
# 4. Build training and development datasets
# ------------------------------------------------------------

cat("\nReading FEVER training data...\n")
train_records <- read_jsonl_records(
  file.path(project_dir, "data", "train.jsonl")
)

cat("Reading FEVER development data...\n")
dev_records <- read_jsonl_records(
  file.path(project_dir, "data", "dev.jsonl")
)

cat("\nRetrieving training evidence...\n")
train_output <- process_records(train_records, "train")

cat("\nRetrieving development evidence...\n")
dev_output <- process_records(dev_records, "dev")

processed_dir <- file.path(project_dir, "data", "processed")

write.csv(
  train_output,
  file.path(processed_dir, "fever_train_with_evidence.csv"),
  row.names = FALSE,
  na = ""
)

write.csv(
  dev_output,
  file.path(processed_dir, "fever_dev_with_evidence.csv"),
  row.names = FALSE,
  na = ""
)

# ------------------------------------------------------------
# 5. Generate retrieval diagnostics
# ------------------------------------------------------------

all_output <- rbind(train_output, dev_output)

retrieval_summary <- aggregate(
  id ~ split + label + evidence_status,
  data = all_output,
  FUN = length
)
names(retrieval_summary)[names(retrieval_summary) == "id"] <- "count"

write.csv(
  retrieval_summary,
  file.path(project_dir, "reports", "evidence_retrieval_summary.csv"),
  row.names = FALSE
)

cat("\n=== Evidence Retrieval Summary ===\n")
print(retrieval_summary)

cat("\nTraining records:", nrow(train_output), "\n")
cat("Development records:", nrow(dev_output), "\n")
cat("Complete evidence groups:",
    sum(all_output$evidence_status == "complete"), "\n")
cat("Partial evidence groups:",
    sum(all_output$evidence_status == "partial"), "\n")

cat("\nDatasets saved in:", processed_dir, "\n")
cat("Retrieval report saved in reports/evidence_retrieval_summary.csv\n")
