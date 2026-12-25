# ============================================================
# TruthLens
# Script 21: Class-Imbalance Investigation
# Baseline vs class-weighted claim-only model
#
# Dataset: FEVER
# Classes: SUPPORTS, REFUTES
# Feature representation: Sparse TF-IDF
# Classifier: Ridge multinomial logistic regression
# ============================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(quanteda)
  library(Matrix)
  library(glmnet)
})

set.seed(42)

# ------------------------------------------------------------
# 1. Paths and configuration
# ------------------------------------------------------------

train_file <- "data/processed/fever_train_normalized_evidence.csv"
dev_file   <- "data/processed/fever_dev_normalized_evidence.csv"

dir.create("reports", showWarnings = FALSE, recursive = TRUE)
dir.create("models", showWarnings = FALSE, recursive = TRUE)

valid_labels <- c("SUPPORTS", "REFUTES")

lambda_grid <- exp(
  seq(log(10), log(0.00001), length.out = 80)
)

# ------------------------------------------------------------
# 2. Load and filter the data
# ------------------------------------------------------------

cat("\nLoading corrected FEVER datasets...\n")

train_raw <- read.csv(
  train_file,
  stringsAsFactors = FALSE,
  check.names = FALSE
)

dev_raw <- read.csv(
  dev_file,
  stringsAsFactors = FALSE,
  check.names = FALSE
)

required_columns <- c(
  "claim",
  "label",
  "evidence_status",
  "evidence_group_complete"
)

for (column_name in required_columns) {
  if (!column_name %in% names(train_raw) ||
      !column_name %in% names(dev_raw)) {
    stop("Missing required column: ", column_name)
  }
}

prepare_binary_data <- function(data, dataset_name) {

  data$label <- trimws(data$label)
  data$evidence_status <- trimws(data$evidence_status)

  data <- data %>%
    filter(
      label %in% valid_labels,
      evidence_status == "complete",
      !is.na(evidence_group_complete),
      evidence_group_complete == TRUE,
      !is.na(claim),
      nzchar(trimws(claim))
    )

  if (nrow(data) == 0) {
    stop("No eligible records found in ", dataset_name)
  }

  data$label <- factor(
    data$label,
    levels = valid_labels
  )

  cat("\n", dataset_name, " records: ", nrow(data), "\n", sep = "")
  print(table(data$label))

  data
}

train_data <- prepare_binary_data(train_raw, "Training")
dev_data   <- prepare_binary_data(dev_raw, "Development")

rm(train_raw, dev_raw)
gc()

# ------------------------------------------------------------
# 3. Build claim-only TF-IDF matrices
# ------------------------------------------------------------

cat("\nBuilding claim-only TF-IDF features...\n")

train_tokens <- tokens(
  corpus(train_data$claim),
  remove_punct = TRUE,
  remove_symbols = TRUE,
  remove_numbers = FALSE,
  split_hyphens = TRUE
)

dev_tokens <- tokens(
  corpus(dev_data$claim),
  remove_punct = TRUE,
  remove_symbols = TRUE,
  remove_numbers = FALSE,
  split_hyphens = TRUE
)

train_dfm <- dfm(train_tokens)

train_dfm <- dfm_trim(
  train_dfm,
  min_docfreq = 5,
  max_docfreq = floor(0.80 * ndoc(train_dfm)),
  docfreq_type = "count"
)

vocabulary <- featnames(train_dfm)

if (length(vocabulary) == 0) {
  stop("Training vocabulary is empty.")
}

dev_dfm <- dfm(dev_tokens)
dev_dfm <- dfm_match(
  dev_dfm,
  features = vocabulary
)

train_counts <- as(train_dfm, "dgCMatrix")
dev_counts   <- as(dev_dfm, "dgCMatrix")

if (ncol(train_counts) != ncol(dev_counts)) {
  stop("Training and development feature counts do not match.")
}

document_frequency <- Matrix::colSums(train_counts > 0)

idf <- log(
  (nrow(train_counts) + 1) /
    (document_frequency + 1)
) + 1

train_tfidf <- train_counts %*% Matrix::Diagonal(x = idf)
dev_tfidf   <- dev_counts %*% Matrix::Diagonal(x = idf)

normalize_rows <- function(matrix_data) {

  row_norms <- sqrt(
    Matrix::rowSums(matrix_data * matrix_data)
  )

  row_norms[row_norms == 0] <- 1

  Matrix::Diagonal(
    x = as.numeric(1 / row_norms)
  ) %*% matrix_data
}

train_tfidf <- normalize_rows(train_tfidf)
dev_tfidf   <- normalize_rows(dev_tfidf)

cat("\nVocabulary size:", length(vocabulary), "\n")
cat(
  "Training matrix:",
  nrow(train_tfidf), "x", ncol(train_tfidf), "\n"
)
cat(
  "Development matrix:",
  nrow(dev_tfidf), "x", ncol(dev_tfidf), "\n"
)

# ------------------------------------------------------------
# 4. Prepare class weights
# ------------------------------------------------------------

class_counts <- table(train_data$label)

cat("\nTraining class counts:\n")
print(class_counts)

# Inverse-frequency weights:
# each class receives equal total weight before normalization.
class_weights <- nrow(train_data) /
  (length(valid_labels) * as.numeric(class_counts))

names(class_weights) <- names(class_counts)

sample_weights <- as.numeric(
  class_weights[as.character(train_data$label)]
)

cat("\nClass weights:\n")
print(class_weights)

cat(
  "\nMean sample weight:",
  round(mean(sample_weights), 4),
  "\n"
)

# ------------------------------------------------------------
# 5. Evaluation function
# ------------------------------------------------------------

evaluate_model <- function(
    model_name,
    use_class_weights = FALSE,
    model_path,
    confusion_path) {

  cat("\n========================================\n")
  cat("Training:", model_name, "\n")
  cat("========================================\n")

  model_args <- list(
    x = train_tfidf,
    y = train_data$label,
    family = "multinomial",
    alpha = 0,
    lambda = lambda_grid,
    type.measure = "deviance",
    nfolds = 3,
    standardize = FALSE,
    control = list(maxit = 100000)
  )

  if (use_class_weights) {
    model_args$weights <- sample_weights
  }

  fit <- do.call(cv.glmnet, model_args)

  probabilities <- predict(
    fit,
    newx = dev_tfidf,
    s = "lambda.min",
    type = "response"
  )

  probability_matrix <- as.matrix(
    probabilities[, , 1, drop = TRUE]
  )

  probability_matrix <- probability_matrix[
    ,
    valid_labels,
    drop = FALSE
  ]

  predicted_labels <- valid_labels[
    max.col(probability_matrix, ties.method = "first")
  ]

  actual_labels <- as.character(dev_data$label)

  confusion <- table(
    Actual = factor(actual_labels, levels = valid_labels),
    Predicted = factor(predicted_labels, levels = valid_labels)
  )

  cat("\nSelected lambda:\n")
  print(fit$lambda.min)

  cat("\nPredicted class distribution:\n")
  print(table(factor(predicted_labels, levels = valid_labels)))

  cat("\nConfusion matrix:\n")
  print(confusion)

  accuracy <- sum(diag(confusion)) / sum(confusion)

  metrics <- data.frame(
    model = model_name,
    class = valid_labels,
    precision = NA_real_,
    recall = NA_real_,
    f1_score = NA_real_,
    support = as.numeric(rowSums(confusion)),
    stringsAsFactors = FALSE
  )

  for (i in seq_along(valid_labels)) {

    class_name <- valid_labels[i]

    tp <- confusion[class_name, class_name]
    predicted_positive <- sum(confusion[, class_name])
    actual_positive <- sum(confusion[class_name, ])

    precision <- if (predicted_positive > 0) {
      tp / predicted_positive
    } else {
      0
    }

    recall <- if (actual_positive > 0) {
      tp / actual_positive
    } else {
      0
    }

    f1 <- if (precision + recall > 0) {
      2 * precision * recall / (precision + recall)
    } else {
      0
    }

    metrics$precision[i] <- precision
    metrics$recall[i] <- recall
    metrics$f1_score[i] <- f1
  }

  macro_f1 <- mean(metrics$f1_score)

  cat("\nAccuracy:", round(accuracy, 4), "\n")
  cat("Macro-F1:", round(macro_f1, 4), "\n")

  confusion_df <- as.data.frame.matrix(confusion)

  confusion_df <- data.frame(
    actual = rownames(confusion_df),
    confusion_df,
    row.names = NULL,
    check.names = FALSE
  )

  names(confusion_df)[-1] <- paste0(
    "predicted_",
    names(confusion_df)[-1]
  )

  write.csv(
    confusion_df,
    confusion_path,
    row.names = FALSE
  )

  saveRDS(fit, model_path)

  list(
    summary = data.frame(
      model = model_name,
      accuracy = accuracy,
      macro_f1 = macro_f1,
      selected_lambda = fit$lambda.min,
      supports_recall = metrics$recall[
        metrics$class == "SUPPORTS"
      ],
      refutes_recall = metrics$recall[
        metrics$class == "REFUTES"
      ],
      refutes_precision = metrics$precision[
        metrics$class == "REFUTES"
      ]
    ),
    metrics = metrics
  )
}

# ------------------------------------------------------------
# 6. Experiment A: Standard baseline
# ------------------------------------------------------------

baseline_result <- evaluate_model(
  model_name = "Claim-only baseline",
  use_class_weights = FALSE,
  model_path = "models/claim_only_baseline_s21.rds",
  confusion_path = "reports/s21_baseline_confusion_matrix.csv"
)

# ------------------------------------------------------------
# 7. Experiment B: Class-weighted model
# ------------------------------------------------------------

weighted_result <- evaluate_model(
  model_name = "Claim-only class-weighted",
  use_class_weights = TRUE,
  model_path = "models/claim_only_class_weighted_s21.rds",
  confusion_path = "reports/s21_weighted_confusion_matrix.csv"
)

# ------------------------------------------------------------
# 8. Save comparison reports
# ------------------------------------------------------------

comparison <- bind_rows(
  baseline_result$summary,
  weighted_result$summary
)

class_metrics <- bind_rows(
  baseline_result$metrics,
  weighted_result$metrics
)

write.csv(
  comparison,
  "reports/class_imbalance_comparison.csv",
  row.names = FALSE
)

write.csv(
  class_metrics,
  "reports/class_imbalance_class_metrics.csv",
  row.names = FALSE
)

cat("\n========================================\n")
cat("CLASS-IMBALANCE EXPERIMENT COMPLETE\n")
cat("========================================\n")

print(comparison)

cat("\nSaved reports:\n")
cat("- reports/class_imbalance_comparison.csv\n")
cat("- reports/class_imbalance_class_metrics.csv\n")
cat("- reports/s21_baseline_confusion_matrix.csv\n")
cat("- reports/s21_weighted_confusion_matrix.csv\n")

cat("\nSaved models:\n")
cat("- models/claim_only_baseline_s21.rds\n")
cat("- models/claim_only_class_weighted_s21.rds\n")

cat(
  "\nResearch note: Compare REFUTES recall and precision ",
  "alongside macro-F1 and accuracy. Class weighting may ",
  "improve recall while reducing precision.\n",
  sep = ""
)