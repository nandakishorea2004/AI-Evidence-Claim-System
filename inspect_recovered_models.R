inspect_model <- function(x, filename) {
  cat("\n========================================\n")
  cat("MODEL:", filename, "\n")

  model <- if (inherits(x, "cv.glmnet")) x else x$model

  if (is.null(model)) {
    cat("No embedded model found.\n")
    return()
  }

  fit <- if (inherits(model, "cv.glmnet")) model$glmnet.fit else model

  cat("Model class:", paste(class(model), collapse = ", "), "\n")

  if (!is.null(fit$classnames)) {
    cat("Classes:", paste(fit$classnames, collapse = ", "), "\n")
  }

  if (!is.null(fit$beta)) {
    cat("Feature count:", nrow(fit$beta), "\n")
    cat("Output classes:", ncol(fit$beta), "\n")
  }

  if (!is.null(model$lambda.min)) {
    cat("Lambda min:", model$lambda.min, "\n")
  }

  if (!is.null(x$threshold)) {
    cat("Threshold:", x$threshold, "\n")
  }

  if (!is.null(x$classes)) {
    cat("Stored classes:", paste(x$classes, collapse = ", "), "\n")
  }

  if (!is.null(x$vocabulary)) {
    cat("Vocabulary size:", length(x$vocabulary), "\n")
  }
}

files <- c(
  "claim_only_baseline_s21.rds",
  "binary_claim_only.rds",
  "binary_claim_plus_evidence.rds",
  "claim_only_evidence_subset.rds",
  "claim_only_s24.rds",
  "claim_only_threshold_tuned_s22.rds",
  "claim_plus_evidence_s24.rds",
  "claim_plus_evidence_subset.rds",
  "tfidf_logistic_model.rds"
)

for (f in files) {
  x <- readRDS(file.path("models", f))
  inspect_model(x, f)
}

cat("\n========================================\n")
cat("TF-IDF METADATA\n")
m <- readRDS("models/tfidf_metadata.rds")
str(m, max.level = 1)

cat("\n========================================\n")
cat("S21 PREPROCESSING METADATA\n")
p <- readRDS("models/shiny_preprocessing_s21.rds")
str(p, max.level = 2)
