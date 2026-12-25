library(Matrix)

candidates <- c(
  "claim_only_evidence_subset.rds",
  "claim_plus_evidence_subset.rds",
  "tfidf_logistic_model.rds"
)

metadata <- readRDS("models/tfidf_metadata.rds")

cat("EXPECTED CLASS ORDER:\n")
print(metadata$class_order)

for (filename in candidates) {

  cat("\n========================================\n")
  cat("MODEL:", filename, "\n")

  obj <- readRDS(file.path("models", filename))
  model <- if (inherits(obj, "cv.glmnet")) obj else obj$model
  fit <- model$glmnet.fit

  cat("Classes:\n")
  print(fit$classnames)

  beta <- fit$beta

  if (is.list(beta)) {
    cat("Number of coefficient groups:", length(beta), "\n")
    cat("Features per group:", nrow(beta[[1]]), "\n")
    cat("Lambda values per group:", ncol(beta[[1]]), "\n")
    model_features <- rownames(beta[[1]])
  } else {
    cat("Coefficient dimensions:\n")
    print(dim(beta))
    model_features <- rownames(beta)
  }

  cat("Model feature count:", length(model_features), "\n")

  if (filename == "tfidf_logistic_model.rds") {
    cat("Metadata feature count:", length(metadata$features), "\n")
    cat("Feature names match metadata:",
        identical(model_features, metadata$features), "\n")
    cat("Class order matches metadata:",
        identical(fit$classnames, metadata$class_order), "\n")
  }

  feature_count <- if (is.list(beta)) nrow(beta[[1]]) else nrow(beta)

  test_matrix <- Matrix(
    0,
    nrow = 2,
    ncol = feature_count,
    sparse = TRUE
  )

  prediction <- tryCatch({
    predict(
      model,
      newx = test_matrix,
      s = "lambda.min",
      type = "response"
    )
  }, error = function(e) {
    cat("PREDICTION ERROR:", conditionMessage(e), "\n")
    NULL
  })

  if (!is.null(prediction)) {
    cat("Prediction successful.\n")
    print(dim(prediction))
    print(prediction)
  }
}

