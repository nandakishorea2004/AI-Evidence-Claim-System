
# ============================================================
# SCRIPT 25: EVIDENCE QUALITY ANALYSIS
# Project: TruthLens
# ============================================================

cat("Starting Script 25: Evidence Quality Analysis\n\n")

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"

dev_file <- file.path(
  project_dir,
  "data/processed/fever_dev_normalized_evidence.csv"
)

prediction_file <- file.path(
  project_dir,
  "reports/s24_claim_evidence_examples.csv"
)

report_dir <- file.path(project_dir, "reports")

dir.create(report_dir, recursive = TRUE, showWarnings = FALSE)

if (!file.exists(dev_file)) {
  stop("Development dataset not found.")
}

if (!file.exists(prediction_file)) {
  stop("Script 24 prediction report not found. Run Script 24 first.")
}

# ------------------------------------------------------------
# 1. Load datasets
# ------------------------------------------------------------

dev_data <- read.csv(
  dev_file,
  stringsAsFactors = FALSE
)

predictions <- read.csv(
  prediction_file,
  stringsAsFactors = FALSE
)

dev_data <- dev_data[
  dev_data$label %in% c("SUPPORTS", "REFUTES") &
    dev_data$evidence_group_complete %in% TRUE,
]

dev_data$claim[is.na(dev_data$claim)] <- ""
dev_data$evidence_text[is.na(dev_data$evidence_text)] <- ""

cat("Complete-evidence development records:", nrow(dev_data), "\n")

# ------------------------------------------------------------
# 2. Calculate text lengths
# ------------------------------------------------------------

dev_data$claim_characters <- nchar(dev_data$claim)
dev_data$evidence_characters <- nchar(dev_data$evidence_text)

dev_data$claim_words <- lengths(
  strsplit(trimws(dev_data$claim), "\\s+")
)

dev_data$evidence_words <- lengths(
  strsplit(trimws(dev_data$evidence_text), "\\s+")
)

dev_data$evidence_is_empty <- trimws(
  dev_data$evidence_text
) == ""

dev_data$evidence_length_group <- cut(
  dev_data$evidence_words,
  breaks = c(-Inf, 0, 10, 30, 75, Inf),
  labels = c(
    "0 words",
    "1-10 words",
    "11-30 words",
    "31-75 words",
    "76+ words"
  ),
  right = TRUE
)

# ------------------------------------------------------------
# 3. Overall evidence quality summary
# ------------------------------------------------------------

quality_summary <- data.frame(
  measure = c(
    "Records",
    "Empty evidence records",
    "Median claim words",
    "Median evidence words",
    "Mean claim words",
    "Mean evidence words",
    "Evidence under 10 words",
    "Evidence over 75 words"
  ),
  value = c(
    nrow(dev_data),
    sum(dev_data$evidence_is_empty),
    median(dev_data$claim_words),
    median(dev_data$evidence_words),
    mean(dev_data$claim_words),
    mean(dev_data$evidence_words),
    sum(dev_data$evidence_words < 10),
    sum(dev_data$evidence_words > 75)
  )
)

write.csv(
  quality_summary,
  file.path(report_dir, "s25_evidence_quality_summary.csv"),
  row.names = FALSE
)

# ------------------------------------------------------------
# 4. Join predictions to evidence data
# ------------------------------------------------------------

analysis_data <- merge(
  dev_data,
  predictions[
    ,
    c(
      "id",
      "claim_only_correct",
      "evidence_model_correct",
      "comparison"
    )
  ],
  by = "id",
  all.x = TRUE
)

analysis_data$evidence_model_error <- !analysis_data$evidence_model_correct

# ------------------------------------------------------------
# 5. Error rate by evidence length
# ------------------------------------------------------------

length_groups <- split(
  analysis_data,
  analysis_data$evidence_length_group,
  drop = TRUE
)

length_results <- do.call(
  rbind,
  lapply(names(length_groups), function(group_name) {
    group_data <- length_groups[[group_name]]

    data.frame(
      evidence_length_group = group_name,
      records = nrow(group_data),
      median_evidence_words = median(group_data$evidence_words),
      claim_only_accuracy = mean(group_data$claim_only_correct, na.rm = TRUE),
      evidence_model_accuracy = mean(
        group_data$evidence_model_correct,
        na.rm = TRUE
      ),
      evidence_model_error_rate = mean(
        !group_data$evidence_model_correct,
        na.rm = TRUE
      )
    )
  })
)

write.csv(
  length_results,
  file.path(report_dir, "s25_error_by_evidence_length.csv"),
  row.names = FALSE
)

# ------------------------------------------------------------
# 6. Evidence-length statistics by true class
# ------------------------------------------------------------

class_length_summary <- do.call(
  rbind,
  lapply(
    split(analysis_data, analysis_data$label),
    function(group_data) {
      data.frame(
        actual_label = group_data$label[1],
        records = nrow(group_data),
        median_claim_words = median(group_data$claim_words),
        median_evidence_words = median(group_data$evidence_words),
        mean_evidence_words = mean(group_data$evidence_words)
      )
    }
  )
)

write.csv(
  class_length_summary,
  file.path(report_dir, "s25_evidence_length_by_class.csv"),
  row.names = FALSE
)

# ------------------------------------------------------------
# 7. Inspect examples where evidence model failed
# ------------------------------------------------------------

failed_examples <- analysis_data[
  !analysis_data$evidence_model_correct,
  c(
    "id",
    "claim",
    "label",
    "evidence_text",
    "claim_words",
    "evidence_words",
    "comparison"
  )
]

failed_examples <- failed_examples[
  order(failed_examples$evidence_words),
]

write.csv(
  failed_examples,
  file.path(report_dir, "s25_evidence_model_errors.csv"),
  row.names = FALSE
)

# ------------------------------------------------------------
# 8. Print results
# ------------------------------------------------------------

cat("\n========== EVIDENCE QUALITY SUMMARY ==========\n")
print(quality_summary, row.names = FALSE)

cat("\n========== ERROR RATE BY EVIDENCE LENGTH ==========\n")
print(length_results, row.names = FALSE)

cat("\n========== EVIDENCE LENGTH BY CLASS ==========\n")
print(class_length_summary, row.names = FALSE)

cat("\n========== EXAMPLE EVIDENCE MODEL ERRORS ==========\n")
print(
  head(
    failed_examples[
      ,
      c("label", "claim", "evidence_words", "evidence_text")
    ],
    10
  ),
  row.names = FALSE
)

cat("\nScript 25 completed successfully.\n")
cat("Reports saved in:", report_dir, "\n")
