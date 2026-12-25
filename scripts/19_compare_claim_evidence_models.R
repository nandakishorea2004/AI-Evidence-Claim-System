# ============================================================
# TruthLens: Claim-Only vs Claim + Evidence
# Improved model comparison with wider lambda search
# ============================================================

library(readr)
library(dplyr)
library(quanteda)
library(Matrix)
library(glmnet)

set.seed(42)

dir.create("models", recursive = TRUE, showWarnings = FALSE)
dir.create("reports", recursive = TRUE, showWarnings = FALSE)

valid_labels <- c("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")

# ------------------------------------------------------------
# 1. Load the corrected evidence datasets
# ------------------------------------------------------------

cat("Loading corrected datasets...\n")

train_all <- read_csv(
  "data/processed/fever_train_normalized_evidence.csv",
  show_col_types = FALSE
)

dev_all <- read_csv(
  "data/processed/fever_dev_normalized_evidence.csv",
  show_col_types = FALSE
)

train_all <- train_all %>%
  filter(
    label %in% valid_labels,
    !is.na(claim),
    nzchar(trimws(claim))
  )

dev_all <- dev_all %>%
  filter(
    label %in% valid_labels,
    !is.na(claim),
    nzchar(trimws(claim))
  )

# Keep complete evidence for SUPPORTS and REFUTES.
# NOT ENOUGH INFO records are retained with empty evidence.
prepare_data <- function(data) {
  data %>%
    filter(
      label %in% valid_labels,
      !is.na(claim),
      nzchar(trimws(claim))
    ) %>%
    filter(
      label == "NOT ENOUGH INFO" |
        evidence_status == "complete"
    ) %>%
    mutate(
      evidence_text = ifelse(
        label == "NOT ENOUGH INFO",
        "",
        coalesce(evidence_text, "")
      )
    )
}

train <- prepare_data(train_all)
dev <- prepare_data(dev_all)

train$label <- factor(train$label, levels = valid_labels)
dev$label <- factor(dev$label, levels = valid_labels)

cat("Training records:", nrow(train), "\n")
cat("Development records:", nrow(dev), "\n")

cat("\nTraining label counts:\n")
print(table(train$label))

cat("\nDevelopment label counts:\n")
print(table(dev$label))

if (nrow(train) == 0 || nrow(dev) == 0) {
  stop("No eligible records available.")
}

if (any(table(train$label) == 0) || any(table(dev$label) == 0)) {
  stop("At least one label is absent from a split.")
}

if (anyNA(train$evidence_text) || anyNA(dev$evidence_text)) {
  stop("Missing evidence_text values remain after data preparation.")
}

# ------------------------------------------------------------
# 2. Lambda search range
# ------------------------------------------------------------

# Test a wider range of regularization strengths.
# Larger lambda values apply stronger regularization.
# Smaller lambda values apply weaker regularization.

lambda_grid <- exp(
  seq(
    log(10),
    log(0.00001),
    length.out = 80
  )
)

cat("\nLambda search range:\n")
cat("Largest lambda:", max(lambda_grid), "\n")
cat("Smallest lambda:", min(lambda_grid), "\n")
cat("Number of lambda values:", length(lambda_grid), "\n")

# ------------------------------------------------------------
# 3. TF-IDF feature engineering
# ------------------------------------------------------------

build_tfidf <- function(train_text, dev_text, experiment_name) {

  cat("\nBuilding TF-IDF features:", experiment_name, "\n")
  flush.console()

  train_corpus <- quanteda::corpus(
    data.frame(text = train_text)
  )

  dev_corpus <- quanteda::corpus(
    data.frame(text = dev_text)
  )

  train_tokens <- quanteda::tokens(
    train_corpus,
    remove_punct = TRUE,
    remove_symbols = TRUE,
    remove_numbers = FALSE
  ) |>
    quanteda::tokens_tolower()

  dev_tokens <- quanteda::tokens(
    dev_corpus,
    remove_punct = TRUE,
    remove_symbols = TRUE,
    remove_numbers = FALSE
  ) |>
    quanteda::tokens_tolower()

  train_dfm <- quanteda::dfm(train_tokens)
  dev_dfm <- quanteda::dfm(dev_tokens)

  # Remove very rare and extremely common terms.
  train_dfm <- quanteda::dfm_trim(
    train_dfm,
    min_docfreq = 5 / nrow(train_dfm),
    max_docfreq = 0.80,
    docfreq_type = "prop"
  )

  if (quanteda::nfeat(train_dfm) == 0) {
    stop("No vocabulary features remain after filtering.")
  }

  # Align development features to the training vocabulary.
  dev_dfm <- quanteda::dfm_match(
    dev_dfm,
    features = quanteda::featnames(train_dfm)
  )

  # Convert directly to sparse matrices to conserve memory.
  X_train <- methods::as(train_dfm, "dgCMatrix")
  X_dev <- methods::as(dev_dfm, "dgCMatrix")

  # Calculate IDF from training data only.
  document_frequency <- Matrix::colSums(X_train > 0)

  idf <- log(
    (nrow(X_train) + 1) / (document_frequency + 1)
  ) + 1

  X_train <- X_train %*% Matrix::Diagonal(x = idf)
  X_dev <- X_dev %*% Matrix::Diagonal(x = idf)

  # L2-normalize each document.
  normalize_rows <- function(X) {

    row_norms <- sqrt(Matrix::rowSums(X ^ 2))
    row_norms[row_norms == 0] <- 1

    X <- Matrix::Diagonal(x = 1 / row_norms) %*% X

    methods::as(X, "dgCMatrix")
  }

  X_train <- normalize_rows(X_train)
  X_dev <- normalize_rows(X_dev)

  cat("Vocabulary size:", ncol(X_train), "\n")
  cat(
    "Training matrix:",
    nrow(X_train), "x", ncol(X_train), "\n"
  )
  cat(
    "Development matrix:",
    nrow(X_dev), "x", ncol(X_dev), "\n"
  )

  return(
    list(
      X_train = X_train,
      X_dev = X_dev
    )
  )
}

# ------------------------------------------------------------
# 4. Model evaluation
# ------------------------------------------------------------

evaluate_model <- function(model_name, fitted_model, X_dev, actual) {

  cat("\nEvaluating:", model_name, "\n")
  flush.console()

  # Predict class probabilities at the selected lambda.
  probabilities <- predict(
    fitted_model,
    newx = X_dev,
    s = "lambda.min",
    type = "response"
  )

  # Multinomial predictions can be returned as a 3D array:
  # observations x classes x lambda values.
  # Extract the single requested lambda safely.
  if (length(dim(probabilities)) == 3) {

    probability_matrix <- probabilities[, , 1, drop = TRUE]

  } else {

    probability_matrix <- as.matrix(probabilities)

  }

  probability_matrix <- as.matrix(probability_matrix)

  # Ensure class names are available for prediction.
  model_class_names <- fitted_model$glmnet.fit$classnames

  if (is.null(colnames(probability_matrix))) {

    if (length(model_class_names) == ncol(probability_matrix)) {

      colnames(probability_matrix) <- model_class_names

    } else {

      stop("Could not identify the predicted probability columns.")

    }
  }

  if (!all(valid_labels %in% colnames(probability_matrix))) {
    stop(
      "Probability matrix does not contain all expected classes: ",
      paste(valid_labels, collapse = ", ")
    )
  }

  # Reorder columns to match the expected label order.
  probability_matrix <- probability_matrix[
    ,
    valid_labels,
    drop = FALSE
  ]

  # Select the class with the highest predicted probability.
  predicted_indices <- max.col(
    probability_matrix,
    ties.method = "first"
  )

  predicted_labels <- factor(
    colnames(probability_matrix)[predicted_indices],
    levels = valid_labels
  )

  actual <- factor(
    as.character(actual),
    levels = valid_labels
  )

  cat("\nSelected lambda:\n")
  print(fitted_model$lambda.min)

  cat("\nModel class names:\n")
  print(model_class_names)

  cat("\nPredicted class distribution:\n")
  print(table(predicted_labels, useNA = "ifany"))

  cat("\nActual class distribution:\n")
  print(table(actual, useNA = "ifany"))

  # Save confusion matrix with consistent class ordering.
  confusion <- table(
    Actual = actual,
    Predicted = predicted_labels
  )

  cat("\nConfusion matrix:\n")
  print(confusion)

  accuracy <- sum(diag(confusion)) / sum(confusion)

  class_metrics <- data.frame(
    model = model_name,
    label = valid_labels,
    precision = NA_real_,
    recall = NA_real_,
    f1 = NA_real_
  )

  for (i in seq_along(valid_labels)) {

    true_positive <- confusion[i, i]
    false_positive <- sum(confusion[, i]) - true_positive
    false_negative <- sum(confusion[i, ]) - true_positive

    precision <- if ((true_positive + false_positive) > 0) {
      true_positive / (true_positive + false_positive)
    } else {
      0
    }

    recall <- if ((true_positive + false_negative) > 0) {
      true_positive / (true_positive + false_negative)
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
    class_metrics$f1[i] <- f1
  }

  cat("\nAccuracy:", round(accuracy, 4), "\n")
  cat("Macro-F1:", round(mean(class_metrics$f1), 4), "\n")

  confusion_filename <- if (model_name == "Claim-only") {
    "reports/claim_only_confusion_matrix.csv"
  } else {
    "reports/claim_plus_evidence_confusion_matrix.csv"
  }

  write.csv(
    as.data.frame.matrix(confusion),
    confusion_filename,
    row.names = TRUE
  )

  return(
    list(
      summary = data.frame(
        model = model_name,
        accuracy = accuracy,
        macro_f1 = mean(class_metrics$f1)
      ),
      class_metrics = class_metrics
    )
  )
}

# ------------------------------------------------------------
# 5. Experiment A: Claim-only model
# ------------------------------------------------------------

cat("\n========================================\n")
cat("EXPERIMENT A: CLAIM-ONLY MODEL\n")
cat("========================================\n")
flush.console()

claim_features <- build_tfidf(
  train$claim,
  dev$claim,
  "Claim-only"
)

claim_model <- glmnet::cv.glmnet(
  x = claim_features$X_train,
  y = train$label,
  family = "multinomial",
  alpha = 0,
  lambda = lambda_grid,
  type.measure = "deviance",
  nfolds = 3,
  standardize = FALSE,
  control = list(maxit = 100000)
)

claim_results <- evaluate_model(
  "Claim-only",
  claim_model,
  claim_features$X_dev,
  dev$label
)

saveRDS(
  claim_model,
  "models/claim_only_evidence_subset.rds"
)

# ------------------------------------------------------------
# 6. Experiment B: Claim + evidence model
# ------------------------------------------------------------

cat("\n========================================\n")
cat("EXPERIMENT B: CLAIM + EVIDENCE MODEL\n")
cat("========================================\n")
flush.console()

combined_train_text <- paste(
  train$claim,
  train$evidence_text,
  sep = " "
)

combined_dev_text <- paste(
  dev$claim,
  dev$evidence_text,
  sep = " "
)

combined_features <- build_tfidf(
  combined_train_text,
  combined_dev_text,
  "Claim + evidence"
)

combined_model <- glmnet::cv.glmnet(
  x = combined_features$X_train,
  y = train$label,
  family = "multinomial",
  alpha = 0,
  lambda = lambda_grid,
  type.measure = "deviance",
  nfolds = 3,
  standardize = FALSE,
  control = list(maxit = 100000)
)

combined_results <- evaluate_model(
  "Claim + evidence",
  combined_model,
  combined_features$X_dev,
  dev$label
)

saveRDS(
  combined_model,
  "models/claim_plus_evidence_subset.rds"
)

# ------------------------------------------------------------
# 7. Save comparison reports
# ------------------------------------------------------------

comparison <- rbind(
  claim_results$summary,
  combined_results$summary
)

class_comparison <- rbind(
  claim_results$class_metrics,
  combined_results$class_metrics
)

write.csv(
  comparison,
  "reports/claim_vs_evidence_model_comparison.csv",
  row.names = FALSE
)

write.csv(
  class_comparison,
  "reports/claim_vs_evidence_class_metrics.csv",
  row.names = FALSE
)

cat("\n========================================\n")
cat("MODEL COMPARISON COMPLETE\n")
cat("========================================\n")

print(comparison)

cat("\nSaved reports:\n")
cat("- reports/claim_vs_evidence_model_comparison.csv\n")
cat("- reports/claim_vs_evidence_class_metrics.csv\n")
cat("- reports/claim_only_confusion_matrix.csv\n")
cat("- reports/claim_plus_evidence_confusion_matrix.csv\n")

cat("\nSaved models:\n")
cat("- models/claim_only_evidence_subset.rds\n")
cat("- models/claim_plus_evidence_subset.rds\n")

cat("\nImportant:\n")
cat(
  "These results are a diagnostic comparison, not final proof ",
  "of hallucination detection performance.\n"
)
