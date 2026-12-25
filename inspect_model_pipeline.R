library(glmnet)

candidates <- c(
  "claim_only_evidence_subset.rds",
  "claim_plus_evidence_subset.rds",
  "tfidf_logistic_model.rds"
)

for (filename in candidates) {
  cat("\n========================================\n")
  cat("MODEL:", filename, "\n")

  obj <- readRDS(file.path("models", filename))
  model <- if (inherits(obj, "cv.glmnet")) obj else obj$model
  fit <- model$glmnet.fit

  cat("\nModel call:\n")
  print(model$call)

  cat("\nUnderlying glmnet call:\n")
  print(fit$call)

  cat("\nTraining observations:\n")
  print(fit$nobs)

  cat("\nFeature count:\n")
  print(nrow(fit$beta[[1]]))

  cat("\nFirst 20 coefficient row names:\n")
  print(head(rownames(fit$beta[[1]]), 20))

  cat("\nLast 10 coefficient row names:\n")
  print(tail(rownames(fit$beta[[1]]), 10))

  cat("\nClass labels:\n")
  print(fit$classnames)

  cat("\nLambda minimum:\n")
  print(model$lambda.min)
}

cat("\n========================================\n")
cat("AVAILABLE MODEL AND METADATA FILES\n")

print(list.files(
  "models",
  pattern = "\\.(rds|RData|rda)$",
  full.names = FALSE,
  ignore.case = TRUE
))

cat("\n========================================\n")
cat("PROJECT DATA AND SCRIPT FILES\n")

project_files <- list.files(
  ".",
  recursive = TRUE,
  full.names = TRUE,
  all.files = FALSE
)

project_files <- project_files[
  !grepl("\\\\.venv|node_modules|\\\\.git", project_files)
]

print(head(
  project_files[
    grepl("\\.(csv|tsv|json|parquet|R|r|Rmd|zip)$",
          project_files, ignore.case = TRUE)
  ],
  100
))
