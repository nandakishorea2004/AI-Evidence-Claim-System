
# ============================================================
# TruthLens: TF-IDF + Multinomial Logistic Regression
# ============================================================

library(jsonlite)
library(dplyr)
library(quanteda)
library(Matrix)
library(glmnet)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"
setwd(project_dir)

set.seed(42)

dir.create("models", showWarnings = FALSE, recursive = TRUE)
dir.create("reports", showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------
# 1. Load FEVER JSONL data safely
# ------------------------------------------------------------

read_jsonl <- function(path) {
  con <- file(path, open = "r")
  on.exit(close(con), add = TRUE)
  jsonlite::stream_in(con, verbose = FALSE)
}

cat("Loading training data...\n")
train <- read_jsonl("data/train.jsonl")

cat("Loading development data...\n")
dev <- read_jsonl("data/dev.jsonl")

valid_labels <- c("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")

train <- train |>
  filter(
    label %in% valid_labels,
    !is.na(claim),
    trimws(claim) != ""
  )

dev <- dev |>
  filter(
    label %in% valid_labels,
    !is.na(claim),
    trimws(claim) != ""
  )

train$label <- factor(train$label, levels = valid_labels)
dev$label <- factor(dev$label, levels = valid_labels)

cat("Training records:", nrow(train), "\n")
cat("Development records:", nrow(dev), "\n")

# ------------------------------------------------------------
# 2. Tokenize claims
# Keep negation words such as "not".
# ------------------------------------------------------------

cat("\nTokenizing claims...\n")

train_tokens <- tokens(
  train$claim,
  remove_punct = TRUE,
  remove_symbols = TRUE
) |>
  tokens_tolower()

dev_tokens <- tokens(
  dev$claim,
  remove_punct = TRUE,
  remove_symbols = TRUE
) |>
  tokens_tolower()

# ------------------------------------------------------------
# 3. Build vocabulary from training data only
# ------------------------------------------------------------

cat("Creating document-feature matrices...\n")

train_dfm <- dfm(train_tokens)
dev_dfm <- dfm(dev_tokens)

train_dfm <- dfm_trim(
  train_dfm,
  min_docfreq = 5 / nrow(train_dfm),
  max_docfreq = 0.80,
  docfreq_type = "prop"
)

feature_names <- featnames(train_dfm)

# Match development data to the training vocabulary
dev_dfm <- dfm_match(
  dev_dfm,
  features = feature_names
)

cat("Vocabulary size:", length(feature_names), "\n")

# ------------------------------------------------------------
# 4. Convert directly to sparse matrices
# ------------------------------------------------------------

cat("Converting to sparse matrices...\n")

X_train <- methods::as(train_dfm, "dgCMatrix")
X_dev <- methods::as(dev_dfm, "dgCMatrix")

stopifnot(inherits(X_train, "sparseMatrix"))
stopifnot(inherits(X_dev, "sparseMatrix"))

cat("Training matrix:", nrow(X_train), "x",
    ncol(X_train), "\n")
cat("Development matrix:", nrow(X_dev), "x",
    ncol(X_dev), "\n")

# Remove token and DFM objects to save memory
rm(train_tokens, dev_tokens, train_dfm, dev_dfm)
invisible(gc())

# ------------------------------------------------------------
# 5. Apply TF-IDF using sparse operations
# ------------------------------------------------------------

cat("Applying TF-IDF weighting...\n")

# Document frequency calculated from training data only
document_frequency <- Matrix::colSums(X_train != 0)

idf <- log(
  (nrow(X_train) + 1) / (document_frequency + 1)
) + 1

# Multiply each feature column by its IDF weight.
# Sparse element-wise multiplication preserves sparsity.
X_train <- X_train %*% Matrix::Diagonal(x = idf)
X_dev <- X_dev %*% Matrix::Diagonal(x = idf)

# L2-normalize rows without converting to dense matrices
train_norms <- sqrt(Matrix::rowSums(X_train ^ 2))
dev_norms <- sqrt(Matrix::rowSums(X_dev ^ 2))

X_train <- Matrix::Diagonal(
  x = 1 / pmax(train_norms, 1e-12)
) %*% X_train

X_dev <- Matrix::Diagonal(
  x = 1 / pmax(dev_norms, 1e-12)
) %*% X_dev

cat("TF-IDF transformation completed.\n")
cat("Training matrix:", nrow(X_train), "x",
    ncol(X_train), "\n")

invisible(gc())

# ------------------------------------------------------------
# 6. Train multinomial logistic regression
# Ridge regularization with 3-fold cross-validation
# ------------------------------------------------------------

cat("\nTraining multinomial logistic regression...\n")
cat("Three-fold cross-validation may take time.\n")

cv_model <- cv.glmnet(
  x = X_train,
  y = train$label,
  family = "multinomial",
  alpha = 0,
  type.measure = "deviance",
  nfolds = 3,
  standardize = FALSE,
  maxit = 100000
)

cat("Selected lambda:", cv_model$lambda.min, "\n")

# ------------------------------------------------------------
# 7. Predict on development data
# ------------------------------------------------------------

cat("\nPredicting development labels...\n")

predicted <- predict(
  cv_model,
  newx = X_dev,
  s = "lambda.min",
  type = "class"
)

predicted <- factor(
  as.vector(predicted),
  levels = valid_labels
)

actual <- dev$label

confusion <- table(
  Predicted = predicted,
  Actual = actual
)

cat("\nConfusion matrix:\n")
print(confusion)

accuracy <- sum(diag(confusion)) / sum(confusion)

# ------------------------------------------------------------
# 8. Calculate per-class precision, recall and F1
# ------------------------------------------------------------

class_results <- data.frame(
  Label = valid_labels,
  Precision = numeric(length(valid_labels)),
  Recall = numeric(length(valid_labels)),
  F1 = numeric(length(valid_labels))
)

for (i in seq_along(valid_labels)) {

  true_positive <- confusion[i, i]
  predicted_count <- sum(confusion[i, ])
  actual_count <- sum(confusion[, i])

  precision <- if (predicted_count > 0) {
    true_positive / predicted_count
  } else {
    0
  }

  recall <- if (actual_count > 0) {
    true_positive / actual_count
  } else {
    0
  }

  f1 <- if (precision + recall > 0) {
    2 * precision * recall / (precision + recall)
  } else {
    0
  }

  class_results$Precision[i] <- precision
  class_results$Recall[i] <- recall
  class_results$F1[i] <- f1
}

macro_f1 <- mean(class_results$F1)

cat("\nAccuracy:", round(accuracy, 4), "\n")
cat("Macro-F1:", round(macro_f1, 4), "\n")

cat("\nPer-class metrics:\n")
print(class_results)

# ------------------------------------------------------------
# 9. Save model and metadata
# ------------------------------------------------------------

cat("\nSaving model and evaluation results...\n")

saveRDS(
  cv_model,
  "models/tfidf_logistic_model.rds"
)

saveRDS(
  list(
    features = feature_names,
    idf = idf,
    class_order = valid_labels,
    selected_lambda = cv_model$lambda.min
  ),
  "models/tfidf_metadata.rds"
)

write.csv(
  class_results,
  "reports/tfidf_logistic_class_metrics.csv",
  row.names = FALSE
)

write.csv(
  as.data.frame.matrix(confusion),
  "reports/tfidf_logistic_confusion_matrix.csv",
  row.names = FALSE
)

summary_results <- data.frame(
  Model = "TF-IDF + Multinomial Logistic Regression",
  Accuracy = accuracy,
  Macro_F1 = macro_f1,
  Vocabulary_Size = length(feature_names),
  Lambda = cv_model$lambda.min
)

write.csv(
  summary_results,
  "reports/tfidf_logistic_summary.csv",
  row.names = FALSE
)

cat("\nBaseline experiment completed successfully.\n")
cat("Model: models/tfidf_logistic_model.rds\n")
cat("Metadata: models/tfidf_metadata.rds\n")
cat("Metrics: reports/tfidf_logistic_class_metrics.csv\n")
cat("Confusion matrix: reports/tfidf_logistic_confusion_matrix.csv\n")
cat("Summary: reports/tfidf_logistic_summary.csv\n")
