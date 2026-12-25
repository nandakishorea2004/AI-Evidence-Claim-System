files <- c(
  "data/processed/fever_train_normalized_evidence.csv",
  "data/processed/fever_dev_normalized_evidence.csv"
)

for (file in files) {
  df <- read.csv(file, stringsAsFactors = FALSE)

  cat("\n========================================\n")
  cat("FILE:", file, "\n")
  cat("========================================\n")

  cat("\nEvidence status by label:\n")
  print(table(df$label, df$evidence_status, useNA = "ifany"))

  cat("\nEvidence group completeness by label:\n")
  print(table(df$label, df$evidence_group_complete, useNA = "ifany"))

  df$has_evidence <- !is.na(df$evidence_text) &
    trimws(df$evidence_text) != ""

  cat("\nEvidence availability by label:\n")
  print(table(df$label, df$has_evidence, useNA = "ifany"))

  cat("\nEvidence availability percentages:\n")
  print(
    round(
      prop.table(table(df$label, df$has_evidence), margin = 1) * 100,
      2
    )
  )
}