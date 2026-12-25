files <- c(
  "data/processed/fever_train_normalized_evidence.csv",
  "data/processed/fever_dev_normalized_evidence.csv"
)

for (file in files) {
  cat("\n====================================\n")
  cat("FILE:", file, "\n")
  cat("====================================\n")

  df <- read.csv(file, stringsAsFactors = FALSE)

  cat("Dimensions:", nrow(df), "rows x", ncol(df), "columns\n")
  cat("\nColumn names:\n")
  print(names(df))

  cat("\nFirst 3 rows:\n")
  print(head(df, 3))

  cat("\nLabel distribution:\n")
  if ("label" %in% names(df)) {
    print(table(df$label, useNA = "ifany"))
  }
}