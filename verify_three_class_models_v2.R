library(glmnet)
library(Matrix)

files <- c(
  "claim_only_evidence_subset.rds",
  "claim_plus_evidence_subset.rds",
  "tfidf_logistic_model.rds"
)

metadata <- readRDS("models/tfidf_metadata.rds")

for (filename in files) {

  cat("\n========================================\n")
  cat("MODEL:", filename, "\n")

  obj <- readRDS(file.path("models", filename))
  model <- if (inherits(obj, "cv.glmnet")) obj else obj$model

  cat("Classes:", paste(model$glmnet.fit$classnames, collapse = ", "), "\n")

  beta <- model$glmnet.fit$beta
  features <- rownames(beta[[1]])

  cat("Feature count:", length(features), "\n")

  if (filename == "tfidf_logistic_model.rds") {

    cat("Identical feature names:",
        identical(features, metadata$features), "\n")

    cat("Same feature set:",
        setequal(features, metadata$features), "\n")

    cat("Features missing from metadata:\n")
    print(head(setdiff(features, metadata$features), 15))

    cat("Features missing from model:\n")
    print(head(setdiff(metadata$features, features), 15))
  }

  x <- Matrix(
    0,
    nrow = 2,
    ncol = length(features),
    sparse = TRUE
  )

  colnames(x) <- features

  prediction <- tryCatch(
    predict(model, newx = x, s = "lambda.min", type = "response"),
    error = function(e) e
  )

  if (inherits(prediction, "error")) {
    cat("PREDICTION FAILED:", conditionMessage(prediction), "\n")
  } else {
    cat("PREDICTION SUCCESSFUL\n")
    cat("Prediction dimensions:\n")
    print(dim(prediction))
    print(prediction)
  }
}
