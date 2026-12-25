d <- read.csv(
  "data/processed/fever_dev_normalized_evidence.csv",
  stringsAsFactors = FALSE
)

cat("Total dev rows:", nrow(d), "\n")
cat("\nOriginal label counts:\n")
print(table(d$label))

f <- d[
  d$label %in% c("SUPPORTS", "REFUTES") &
    d$evidence_group_complete %in% TRUE,
]

cat("\nFiltered S24 rows:", nrow(f), "\n")
cat("\nFiltered label counts:\n")
print(table(f$label))
