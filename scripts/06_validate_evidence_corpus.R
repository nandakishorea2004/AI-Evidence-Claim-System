
library(jsonlite)

# Evidence corpus is stored on D: to save space on C:
evidence_path <- "D:/TruthLens_Evidence/wiki_evidence.jsonl"

# Reports will be saved in the existing project
project_path <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"
report_path <- file.path(project_path, "reports")

if (!dir.exists(report_path)) {
  dir.create(report_path, recursive = TRUE)
}

if (!file.exists(evidence_path)) {
  stop("Evidence corpus not found: ", evidence_path)
}

cat("Reading evidence corpus...\n")

# Read one JSON record at a time to limit memory usage
con <- file(evidence_path, open = "r", encoding = "UTF-8")

total_records <- 0L
empty_ids <- 0L
empty_lines <- 0L
total_sentences <- 0L
samples <- list()

repeat {
  batch <- readLines(con, n = 100, warn = FALSE)

  if (length(batch) == 0) break

  for (line in batch) {
    if (!nzchar(trimws(line))) next

    record <- tryCatch(
      fromJSON(line, simplifyVector = FALSE),
      error = function(e) NULL
    )

    if (is.null(record)) next

    total_records <- total_records + 1L

    page_id <- record$id
    page_lines <- record$lines

    if (is.null(page_id) || !nzchar(as.character(page_id))) {
      empty_ids <- empty_ids + 1L
    }

    if (is.null(page_lines) || !nzchar(as.character(page_lines))) {
      empty_lines <- empty_lines + 1L
    } else {
      # FEVER Wikipedia lines are typically newline-separated.
      sentence_lines <- strsplit(
        as.character(page_lines), "\n", fixed = TRUE
      )[[1]]

      total_sentences <- total_sentences +
        sum(nzchar(trimws(sentence_lines)))
    }

    if (length(samples) < 5) {
      samples[[length(samples) + 1L]] <- data.frame(
        page_id = as.character(page_id),
        text_characters = nchar(as.character(record$text)),
        lines_characters = nchar(as.character(page_lines))
      )
    }
  }

  cat("Records checked:", total_records, "\n")
}

close(con)

summary <- data.frame(
  metric = c(
    "Records read",
    "Records with empty page IDs",
    "Records with empty lines",
    "Non-empty sentence lines counted"
  ),
  value = c(
    total_records,
    empty_ids,
    empty_lines,
    total_sentences
  )
)

print(summary)

write.csv(
  summary,
  file.path(report_path, "evidence_corpus_validation.csv"),
  row.names = FALSE
)

if (length(samples) > 0) {
  sample_table <- do.call(rbind, samples)
  print(sample_table)

  write.csv(
    sample_table,
    file.path(report_path, "evidence_corpus_samples.csv"),
    row.names = FALSE
  )
}

cat("\nValidation reports saved in:", report_path, "\n")
