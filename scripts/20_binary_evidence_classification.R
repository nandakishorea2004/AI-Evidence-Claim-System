# ============================================================
# TruthLens
# Script 20: Binary Evidence Classification
# Compare claim-only vs claim-plus-evidence models
# Target labels: SUPPORTS and REFUTES
# ============================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(quanteda)
  library(Matrix)
  library(glmnet)
})

set.seed(42)

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

train_file <- "data/processed/fever_train_normalized_evidence.csv"
dev_file   <- "data/processed/fever_dev_normalized_evidence.csv"

dir.create("reports", showWarnings = FALSE, recursive = TRUE)
dir.create("models", showWarnings = FALSE, recursive = TRUE)

valid_labels <- c("SUPPORTS", "REFUTES")

lambda_grid <- exp(seq(log(10), log(0.00001), length.out = 80))

# ------------------------------------------------------------
# 2. Load and prepare data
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
  "evidence_text",
  "evidence_status",
  "evidence_group_complete"
)

for (column_name in required_columns) {
  if (!column_name %in% names(train_raw) ||
      !column_name %in% names(dev_raw)) {
    stop("Required column is missing: ", column_name)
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
      nzchar(trimws(claim)),
      !is.na(evidence_text),
      nzchar(trimws(evidence_text))
    )

  if (nrow(data) == 0) {
    stop(
      "No complete binary-classification records found in ",
      dataset_name,
      ". Check evidence_status and evidence_group_complete values."
    )
  }

  data$label <- factor(data$label, levels = valid_labels)

  cat("\n", dataset_name, " records: ", nrow(data), "\n", sep = "")
  print(table(data$label))

  data
}

train_data <- prepare_binary_data(train_raw, "Training")
dev_data   <- prepare_binary_data(dev_raw, "Development")

rm(train_raw, dev_raw)
gc()

# ------------------------------------------------------------
# 3. Build sparse TF-IDF features
# ------------------------------------------------------------

build_tfidf_features <- function(
    train_text,
    dev_text,
    feature_name,
    min_docfreq = 5,
    max_docfreq = 0.80) {

  cat("\nBuilding TF-IDF features: ", feature_name, "\n", sep = "")

  train_text[is.na(train_text)] <- ""
  dev_text[is.na(dev_text)] <- ""

  train_corpus <- corpus(train_text)
  dev_corpus <- corpus(dev_text)

  train_tokens <- tokens(
    train_corpus,
    remove_punct = TRUE,
    remove_symbols = TRUE,
    remove_numbers = FALSE,
    split_hyphens = TRUE
  )

  dev_tokens <- tokens(
    dev_corpus,
    remove_punct = TRUE,
    remove_symbols = TRUE,
    remove_numbers = FALSE,
    split_hyphens = TRUE
  )

  train_dfm <- dfm(train_tokens)

  # Convert the maximum document-frequency proportion
# into a document count because docfreq_type is "count".
max_docfreq_count <- floor(
  max_docfreq * ndoc(train_dfm)
)

train_dfm <- dfm_trim(
  train_dfm,
  min_docfreq = min_docfreq,
  max_docfreq = max_docfreq_count,
  docfreq_type = "count"
)

  vocabulary <- featnames(train_dfm)

  if (length(vocabulary) == 0) {
    stop("The feature vocabulary is empty for: ", feature_name)
  }

  # Build the development document-feature matrix.
dev_dfm <- dfm(dev_tokens)

# Match its features and column order to the training vocabulary.
dev_dfm <- dfm_match(
  dev_dfm,
  features = vocabulary
)

  train_counts <- as(train_dfm, "dgCMatrix")
  dev_counts   <- as(dev_dfm, "dgCMatrix")

  # Calculate inverse document frequency from training data only.
  document_frequency <- Matrix::colSums(train_counts > 0)

  idf <- log(
    (nrow(train_counts) + 1) /
      (document_frequency + 1)
  ) + 1

  train_tfidf <- train_counts %*% Matrix::Diagonal(x = idf)
  dev_tfidf   <- dev_counts %*% Matrix::Diagonal(x = idf)

  # L2-normalize each document while preserving sparse matrices.
  normalize_rows <- function(matrix_data) {

  row_norms <- sqrt(
    Matrix::rowSums(matrix_data * matrix_data)
  )

  row_norms[row_norms == 0] <- 1

  # Scale each document (row) by its own L2 norm.
  normalized_matrix <- Matrix::Diagonal(
    x = as.numeric(1 / row_norms)
  ) %*% matrix_data

  normalized_matrix
}

  train_tfidf <- normalize_rows(train_tfidf)
  dev_tfidf   <- normalize_rows(dev_tfidf)

  cat("Vocabulary size:", length(vocabulary), "\n")
  cat(
    "Training matrix:",
    nrow(train_tfidf), "x", ncol(train_tfidf), "\n"
  )
  cat(
    "Development matrix:",
    nrow(dev_tfidf), "x", ncol(dev_tfidf), "\n"
  )

  list(
    train = train_tfidf,
    dev = dev_tfidf,
    vocabulary = vocabulary
  )
}

# ------------------------------------------------------------
# 4. Evaluate a binary classification model
# ------------------------------------------------------------

evaluate_binary_model <- function(
    train_matrix,
    dev_matrix,
    train_labels,
    dev_labels,
    model_name,
    model_file,
    lambda_file_prefix) {

  cat("\n----------------------------------------\n")
  cat("Training:", model_name, "\n")
  cat("----------------------------------------\n")

  fit <- cv.glmnet(
    x = train_matrix,
    y = train_labels,
    family = "multinomial",
    alpha = 0,
    lambda = lambda_grid,
    type.measure = "deviance",
    nfolds = 3,
    standardize = FALSE,
    control = list(maxit = 100000)
  )

  probabilities <- predict(
    fit,
    newx = dev_matrix,
    s = "lambda.min",
    type = "response"
  )

  probability_matrix <- probabilities[, , 1, drop = TRUE]
  probability_matrix <- as.matrix(probability_matrix)

  if (is.null(colnames(probability_matrix))) {
    stop("Prediction probabilities have no class names.")
  }

  probability_matrix <- probability_matrix[
    ,
    valid_labels,
    drop = FALSE
  ]

  predicted_indices <- max.col(
    probability_matrix,
    ties.method = "first"
  )

  predicted_labels <- valid_labels[predicted_indices]

  actual_labels <- as.character(dev_labels)

  confusion <- table(
    Actual = factor(actual_labels, levels = valid_labels),
    Predicted = factor(predicted_labels, levels = valid_labels)
  )

  cat("\nSelected lambda:\n")
  print(fit$lambda.min)

  cat("\nPredicted class distribution:\n")
  print(table(factor(predicted_labels, levels = valid_labels)))

  cat("\nActual class distribution:\n")
  print(table(factor(actual_labels, levels = valid_labels)))

  cat("\nConfusion matrix:\n")
  print(confusion)

  accuracy <- sum(diag(confusion)) / sum(confusion)

  class_metrics <- data.frame(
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

    true_positive <- confusion[class_name, class_name]
    predicted_positive <- sum(confusion[, class_name])
    actual_positive <- sum(confusion[class_name, ])

    precision <- if (predicted_positive > 0) {
      true_positive / predicted_positive
    } else {
      0
    }

    recall <- if (actual_positive > 0) {
      true_positive / actual_positive
    } else {
      0
    }

    f1 <- if ((precision + recall) > 0) {
      2 * precision * recall / (precision + recall)
    } else {
      0
    }

    class_metrics$precision[i] <- precision
    class_metrics$recall[i] <- recall
    class_metrics$f1_score[i] <- f1
  }

  macro_f1 <- mean(class_metrics$f1_score)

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
    paste0(lambda_file_prefix, "_confusion_matrix.csv"),
    row.names = FALSE
  )

  saveRDS(fit, model_file)

  list(
    summary = data.frame(
      model = model_name,
      accuracy = accuracy,
      macro_f1 = macro_f1,
      selected_lambda = fit$lambda.min,
      train_rows = length(train_labels),
      dev_rows = length(dev_labels)
    ),
    class_metrics = class_metrics
  )
}

# ------------------------------------------------------------
# 5. Experiment A: Claim-only
# ------------------------------------------------------------

cat("\n========================================\n")
cat("EXPERIMENT A: CLAIM-ONLY BINARY MODEL\n")
cat("========================================\n")

claim_features <- build_tfidf_features(
  train_text = train_data$claim,
  dev_text = dev_data$claim,
  feature_name = "Binary claim-only"
)

result_claim <- evaluate_binary_model(
  train_matrix = claim_features$train,
  dev_matrix = claim_features$dev,
  train_labels = train_data$label,
  dev_labels = dev_data$label,
  model_name = "Claim-only binary",
  model_file = "models/binary_claim_only.rds",
  lambda_file_prefix = "reports/binary_claim_only"
)

rm(claim_features)
gc()

# ------------------------------------------------------------
# 6. Experiment B: Claim + evidence
# ------------------------------------------------------------

cat("\n========================================\n")
cat("EXPERIMENT B: CLAIM + EVIDENCE BINARY MODEL\n")
cat("========================================\n")

combined_train_text <- paste(
  "claim:",
  train_data$claim,
  "evidence:",
  train_data$evidence_text
)

combined_dev_text <- paste(
  "claim:",
  dev_data$claim,
  "evidence:",
  dev_data$evidence_text
)

combined_features <- build_tfidf_features(
  train_text = combined_train_text,
  dev_text = combined_dev_text,
  feature_name = "Binary claim + evidence"
)

result_combined <- evaluate_binary_model(
  train_matrix = combined_features$train,
  dev_matrix = combined_features$dev,
  train_labels = train_data$label,
  dev_labels = dev_data$label,
  model_name = "Claim + evidence binary",
  model_file = "models/binary_claim_plus_evidence.rds",
  lambda_file_prefix = "reports/binary_claim_plus_evidence"
)

# ------------------------------------------------------------
# 7. Save comparison reports
# ------------------------------------------------------------

comparison <- bind_rows(
  result_claim$summary,
  result_combined$summary
)

all_class_metrics <- bind_rows(
  result_claim$class_metrics,
  result_combined$class_metrics
)

write.csv(
  comparison,
  "reports/binary_model_comparison.csv",
  row.names = FALSE
)

write.csv(
  all_class_metrics,
  "reports/binary_class_metrics.csv",
  row.names = FALSE
)

cat("\n========================================\n")
cat("BINARY MODEL COMPARISON COMPLETE\n")
cat("========================================\n")

print(comparison)

cat("\nSaved reports:\n")
cat("- reports/binary_model_comparison.csv\n")
cat("- reports/binary_class_metrics.csv\n")
cat("- reports/binary_claim_only_confusion_matrix.csv\n")
cat("- reports/binary_claim_plus_evidence_confusion_matrix.csv\n")

cat("\nSaved models:\n")
cat("- models/binary_claim_only.rds\n")
cat("- models/binary_claim_plus_evidence.rds\n")

cat(
  "\nResearch note: This is a FEVER fact-verification experiment. ",
  "It does not alone establish performance on AI-generated hallucinations.\n",
  sep = ""
)