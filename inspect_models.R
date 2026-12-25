files <- c(
  "models/claim_only_s24.rds",
  "models/claim_plus_evidence_s24.rds"
)

for (f in files) {
  cat("\n====================================\n")
  cat("MODEL:", f, "\n")

  x <- readRDS(f)

  cat("Object fields:", paste(names(x), collapse = ", "), "\n")
  cat("Vocabulary size:", length(x[["vocabulary"]]), "\n")
  cat("IDF size:", length(x[["idf"]]), "\n")
  cat("Threshold:", x[["threshold"]], "\n")

  model <- x[["model"]]

  cat("Nested model class:", paste(class(model), collapse = ", "), "\n")

  if (!is.null(model[["glmnet.fit"]])) {
    fit <- model[["glmnet.fit"]]
    cat("Model classes:", paste(fit[["classnames"]], collapse = ", "), "\n")
    cat("Model dimensions:", paste(fit[["dim"]], collapse = " x "), "\n")
  }

  if (!is.null(model[["classnames"]])) {
    cat("Class names:", paste(model[["classnames"]], collapse = ", "), "\n")
  }
}
