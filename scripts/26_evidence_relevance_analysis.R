
# ============================================================
# Script 26: Evidence Relevance Analysis
# Project: AI Hallucination Detection
#
# Purpose:
# 1. Measure lexical overlap between claims and evidence.
# 2. Compare prediction accuracy across overlap groups.
# 3. Identify errors associated with low lexical overlap.
#
# Important:
# Lexical overlap is only a simple relevance indicator.
# It does not prove that evidence supports or refutes a claim.
# ============================================================

cat("Starting Script 26: Evidence Relevance Analysis\n\n")

project_dir <- normalizePath(
  ".",
  winslash = "/",
  mustWork = TRUE
)

processed_file <- file.path(
  project_dir,
  "data/processed/fever_dev_normalized_evidence.csv"
)

prediction_file <- file.path(
  project_dir,
  "reports/s24_claim_evidence_examples.csv"
)

report_dir <- file.path(project_dir, "reports")

if (!file.exists(processed_file)) {
  stop("Missing file: ", processed_file)
}

if (!file.exists(prediction_file)) {
  stop("Missing file: ", prediction_file)
}

# ------------------------------------------------------------
# 1. Load datasets
# ------------------------------------------------------------

evidence_data <- read.csv(
  processed_file,
  stringsAsFactors = FALSE,
  check.names = FALSE
)

predictions <- read.csv(
  prediction_file,
  stringsAsFactors = FALSE,
  check.names = FALSE
)

cat("Evidence records loaded:", nrow(evidence_data), "\n")
cat("Prediction records loaded:", nrow(predictions), "\n\n")

# ------------------------------------------------------------
# 2. Validate required columns
# ------------------------------------------------------------

required_evidence <- c(
  "id", "claim", "label", "evidence_text",
  "evidence_group_complete"
)

missing_evidence <- setdiff(
  required_evidence,
  names(evidence_data)
)

if (length(missing_evidence) > 0) {
  stop(
    "Missing columns in normalized evidence file: ",
    paste(missing_evidence, collapse = ", ")
  )
}

if (!"id" %in% names(predictions)) {
  stop("The Script 24 prediction file must contain an 'id' column.")
}

# Find the evidence-model correctness column.
correct_candidates <- c(
  "evidence_model_correct",
  "claim_evidence_correct"
)

correct_column <- intersect(
  correct_candidates,
  names(predictions)
)

if (length(correct_column) == 0) {
  stop(
    "Could not find the evidence-model correctness column. ",
    "Available prediction columns: ",
    paste(names(predictions), collapse = ", ")
  )
}

correct_column <- correct_column[1]

# ------------------------------------------------------------
# 3. Select complete-evidence SUPPORTS/REFUTES records
# ------------------------------------------------------------

evidence_data$id <- as.character(evidence_data$id)
predictions$id <- as.character(predictions$id)

evidence_data$label <- trimws(
  as.character(evidence_data$label)
)

evidence_data$evidence_text[
  is.na(evidence_data$evidence_text)
] <- ""

evidence_data$claim[
  is.na(evidence_data$claim)
] <- ""

analysis_evidence <- evidence_data[
  evidence_data$label %in% c("SUPPORTS", "REFUTES") &
    !is.na(evidence_data$evidence_group_complete) &
    evidence_data$evidence_group_complete %in% TRUE,
  c("id", "claim", "label", "evidence_text"),
  drop = FALSE
]

# Remove duplicate IDs if present.
analysis_evidence <- analysis_evidence[
  !duplicated(analysis_evidence$id),
]

predictions <- predictions[
  !duplicated(predictions$id),
]

# Use the claim and actual label from the normalized dataset.
# Keep the correctness value produced by Script 24.
correctness_data <- predictions[
  ,
  c("id", correct_column),
  drop = FALSE
]

names(correctness_data)[2] <- "evidence_model_correct"

analysis_data <- merge(
  analysis_evidence,
  correctness_data,
  by = "id",
  all = FALSE
)

analysis_data <- analysis_data[
  !is.na(analysis_data$evidence_model_correct),
]

if (nrow(analysis_data) == 0) {
  stop(
    "No matching records found. Check that Script 24 predictions ",
    "and normalized evidence use the same record IDs."
  )
}

# Ensure correctness is logical.
if (is.character(analysis_data$evidence_model_correct)) {
  analysis_data$evidence_model_correct <- toupper(
    analysis_data$evidence_model_correct
  ) %in% c("TRUE", "T", "1", "YES")
}

# ------------------------------------------------------------
# 4. Tokenization and lexical overlap
# ------------------------------------------------------------

tokenize_words <- function(text_value) {
  text_value <- tolower(as.character(text_value))
  text_value[is.na(text_value)] <- ""

  # Keep alphabetic/numeric word tokens.
  tokens <- unlist(
    strsplit(
      gsub("[^[:alnum:]]+", " ", text_value),
      "\\s+"
    ),
    use.names = FALSE
  )

  tokens <- tokens[nzchar(tokens)]

  # Ignore one-character tokens for a more stable comparison.
  tokens[nchar(tokens) > 1]
}

calculate_overlap <- function(claim, evidence) {
  claim_words <- unique(tokenize_words(claim))
  evidence_words <- unique(tokenize_words(evidence))

  if (length(claim_words) == 0 ||
      length(evidence_words) == 0) {
    return(c(
      shared_terms = 0,
      claim_coverage = 0,
      jaccard_overlap = 0
    ))
  }

  shared <- intersect(claim_words, evidence_words)
  union_words <- union(claim_words, evidence_words)

  c(
    shared_terms = length(shared),
    claim_coverage = length(shared) / length(claim_words),
    jaccard_overlap = length(shared) / length(union_words)
  )
}

overlap_values <- t(vapply(
  seq_len(nrow(analysis_data)),
  function(i) {
    calculate_overlap(
      analysis_data$claim[i],
      analysis_data$evidence_text[i]
    )
  },
  FUN.VALUE = c(
    shared_terms = 0,
    claim_coverage = 0,
    jaccard_overlap = 0
  )
))

analysis_data$shared_terms <- overlap_values[, "shared_terms"]
analysis_data$claim_coverage <- overlap_values[, "claim_coverage"]
analysis_data$jaccard_overlap <- overlap_values[, "jaccard_overlap"]

# ------------------------------------------------------------
# 5. Group records by claim vocabulary coverage
# ------------------------------------------------------------

analysis_data$overlap_group <- cut(
  analysis_data$claim_coverage,
  breaks = c(-Inf, 0, 0.25, 0.50, 0.75, Inf),
  labels = c(
    "0%: No shared terms",
    ">0-25%: Low",
    ">25-50%: Moderate",
    ">50-75%: High",
    ">75%: Very high"
  ),
  right = TRUE
)

# ------------------------------------------------------------
# 6. Summary by overlap group
# ------------------------------------------------------------

group_names <- levels(analysis_data$overlap_group)

overlap_summary <- do.call(
  rbind,
  lapply(group_names, function(group_name) {
    group_data <- analysis_data[
      analysis_data$overlap_group == group_name,
      ,
      drop = FALSE
    ]

    if (nrow(group_data) == 0) {
      return(data.frame(
        overlap_group = group_name,
        records = 0,
        mean_shared_terms = NA_real_,
        mean_claim_coverage = NA_real_,
        mean_jaccard_overlap = NA_real_,
        evidence_model_accuracy = NA_real_
      ))
    }

    data.frame(
      overlap_group = group_name,
      records = nrow(group_data),
      mean_shared_terms = mean(group_data$shared_terms),
      mean_claim_coverage = mean(group_data$claim_coverage),
      mean_jaccard_overlap = mean(group_data$jaccard_overlap),
      evidence_model_accuracy = mean(
        group_data$evidence_model_correct
      )
    )
  })
)

# ------------------------------------------------------------
# 7. Compare overlap and errors by actual label
# ------------------------------------------------------------

class_summary <- do.call(
  rbind,
  lapply(
    split(analysis_data, analysis_data$label),
    function(group_data) {
      data.frame(
        actual_label = group_data$label[1],
        records = nrow(group_data),
        mean_shared_terms = mean(group_data$shared_terms),
        mean_claim_coverage = mean(group_data$claim_coverage),
        mean_jaccard_overlap = mean(group_data$jaccard_overlap),
        evidence_model_accuracy = mean(
          group_data$evidence_model_correct
        )
      )
    }
  )
)

# ------------------------------------------------------------
# 8. Save error records for inspection
# ------------------------------------------------------------

error_data <- analysis_data[
  !analysis_data$evidence_model_correct,
  ,
  drop = FALSE
]

error_data <- error_data[
  order(error_data$claim_coverage),
  ,
  drop = FALSE
]

# Retain useful columns for manual analysis.
error_columns <- c(
  "id", "label", "claim", "evidence_text",
  "shared_terms", "claim_coverage", "jaccard_overlap",
  "overlap_group", "evidence_model_correct"
)

error_data <- error_data[
  ,
  intersect(error_columns, names(error_data)),
  drop = FALSE
]

# ------------------------------------------------------------
# 9. Save reports
# ------------------------------------------------------------

write.csv(
  overlap_summary,
  file.path(report_dir, "s26_evidence_overlap_summary.csv"),
  row.names = FALSE
)

write.csv(
  class_summary,
  file.path(report_dir, "s26_overlap_by_class.csv"),
  row.names = FALSE
)

write.csv(
  analysis_data,
  file.path(report_dir, "s26_all_overlap_scores.csv"),
  row.names = FALSE
)

write.csv(
  error_data,
  file.path(report_dir, "s26_low_overlap_model_errors.csv"),
  row.names = FALSE
)

# ------------------------------------------------------------
# 10. Print results
# ------------------------------------------------------------

cat("\n========== SCRIPT 26: RESULTS ==========\n")
cat("Records analysed:", nrow(analysis_data), "\n")
cat(
  "Records with no shared terms:",
  sum(analysis_data$shared_terms == 0),
  "\n"
)
cat(
  "Overall evidence-model accuracy:",
  round(mean(analysis_data$evidence_model_correct) * 100, 2),
  "%\n"
)

cat("\n========== ACCURACY BY LEXICAL OVERLAP ==========\n")
print(overlap_summary, row.names = FALSE)

cat("\n========== OVERLAP BY ACTUAL CLASS ==========\n")
print(class_summary, row.names = FALSE)

cat("\n========== LOW-OVERLAP MODEL ERRORS ==========\n")
cat("Misclassified records:", nrow(error_data), "\n")

if (nrow(error_data) > 0) {
  print(
    head(
      error_data[
        ,
        intersect(
          c(
            "label", "claim", "shared_terms",
            "claim_coverage", "evidence_text"
          ),
          names(error_data)
        ),
        drop = FALSE
      ],
      10
    ),
    row.names = FALSE
  )
}

cat("\nScript 26 completed successfully.\n")
cat("Reports saved in:", report_dir, "\n")
