files <- c(
  "data/processed/fever_train_normalized_evidence.csv",
  "data/processed/fever_dev_normalized_evidence.csv",
  "data/processed/fever_train_with_evidence.csv",
  "data/processed/fever_dev_with_evidence.csv"
)

for (f in files) {
  if (file.exists(f)) {
    cat("\n====================================\n")
    cat("DATASET:", f, "\n")

    x <- read.csv(f, nrows = 3, stringsAsFactors = FALSE)

    cat("Columns:\n")
    print(names(x))

    cat("Sample records:\n")
    print(x)
  }
}
