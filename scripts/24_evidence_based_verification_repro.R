
# ============================================================
# SCRIPT 24: EVIDENCE-BASED VERIFICATION
# Project: TruthLens
# ============================================================

suppressPackageStartupMessages({
  library(quanteda)
  library(Matrix)
  library(glmnet)
})

cat("Starting Script 24: Evidence-Based Verification\n\n")

# ------------------------------------------------------------
# 1. Paths
# ------------------------------------------------------------

project_dir <- "C:/Users/NANDAKISHORE/Downloads/AI Hallucination Detection"

train_file <- file.path(
  project_dir,
  "data/processed/fever_train_normalized_evidence.csv"
)

dev_file <- file.path(
  project_dir,
  "data/processed/fever_dev_normalized_evidence.csv"
)

report_dir <- file.path(project_dir, "reports")
model_dir <- file.path(project_dir, "models")

dir.create(report_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(model_dir, recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------
# 2. Load data
# ------------------------------------------------------------

train_data <- read.csv(train_file, stringsAsFactors = FALSE)
dev_data <- read.csv(dev_file, stringsAsFactors = FALSE)

# Binary experiment: only SUPPORTS/REFUTES with complete evidence.
filter_data <- function(data) {
  data <- data[
    data$label %in% c("SUPPORTS", "REFUTES") &
      data$evidence_group_complete %in% TRUE,
  ]

  data$claim[is.na(data$claim)] <- ""
  data$evidence_text[is.na(data$evidence_text)] <- ""

  data
}

train_data <- filter_data(train_data)
dev_data <- filter_data(dev_data)

cat("Training rows:", nrow(train_data), "\n")
cat("Development rows:", nrow(dev_data), "\n\n")

# ------------------------------------------------------------
# 3. Prepare claim-only and claim-plus-evidence text
# ------------------------------------------------------------

train_claim <- train_data$claim
dev_claim <- dev_data$claim

train_combined <- paste(
  train_data$claim,
  train_data$evidence_text,
  sep = " evidence "
)

dev_combined <- paste(
  dev_data$claim,
  dev_data$evidence_text,
  sep = " evidence "
)

# ------------------------------------------------------------
# 4. Helper functions
# ------------------------------------------------------------

make_tokens <- function(text) {
  tokens(
    corpus(text),
    remove_punct = TRUE,
    remove_symbols = TRUE,
    remove_numbers = FALSE
  ) |>
    tokens_tolower()
}

fit_text_features <- function(train_text, new_text) {
  train_tokens <- make_tokens(train_text)
  train_dfm <- dfm(train_tokens)

  train_dfm <- dfm_trim(
    train_dfm,
    min_docfreq = 5,
    max_docfreq = floor(0.80 * ndoc(train_dfm)),
    docfreq_type = "count"
  )

  vocabulary <- featnames(train_dfm)

  if (length(vocabulary) == 0) {
    stop("No vocabulary features remain after trimming.")
  }

  new_dfm <- dfm(make_tokens(new_text))
  new_dfm <- dfm_match(new_dfm, features = vocabulary)

  train_matrix <- as(train_dfm, "dgCMatrix")
  new_matrix <- as(new_dfm, "dgCMatrix")

  idf <- log(
    (ndoc(train_dfm) + 1) /
      (colSums(train_matrix != 0) + 1)
  ) + 1

  apply_tfidf <- function(x) {
    weighted <- x %*% Diagonal(x = as.numeric(idf))
    norms <- sqrt(rowSums(weighted ^ 2))
    norms[norms == 0] <- 1

    Diagonal(x = 1 / norms) %*% weighted
  }

  list(
    train = apply_tfidf(train_matrix),
    new = apply_tfidf(new_matrix),
    vocabulary = vocabulary,
    idf = idf
  )
}

fit_binary_model <- function(x, labels) {
  y <- factor(labels, levels = c("SUPPORTS", "REFUTES"))

  counts <- table(y)
  weights_by_class <- length(y) /
    (length(counts) * as.numeric(counts))
  names(weights_by_class) <- names(counts)

  observation_weights <- weights_by_class[as.character(y)]

  set.seed(20261108)

  cv.glmnet(
    x = x,
    y = y,
    family = "binomial",
    alpha = 0,
    weights = observation_weights,
    type.measure = "deviance",
    nfolds = 3,
    lambda = 10^seq(-5, 1, length.out = 30),
    standardize = FALSE,
    control = list(maxit = 100000)
  )
}

evaluate_binary <- function(actual, predicted, model_name) {
  actual <- factor(actual, levels = c("SUPPORTS", "REFUTES"))
  predicted <- factor(predicted, levels = c("SUPPORTS", "REFUTES"))

  cm <- table(Actual = actual, Predicted = predicted)

  metrics <- lapply(c("SUPPORTS", "REFUTES"), function(class_name) {
    tp <- cm[class_name, class_name]
    fp <- sum(cm[, class_name]) - tp
    fn <- sum(cm[class_name, ]) - tp

    precision <- if (tp + fp > 0) tp / (tp + fp) else 0
    recall <- if (tp + fn > 0) tp / (tp + fn) else 0
    f1 <- if (precision + recall > 0) {
      2 * precision * recall / (precision + recall)
    } else {
      0
    }

    data.frame(
      model = model_name,
      class = class_name,
      precision = precision,
      recall = recall,
      F1 = f1,
      support = sum(cm[class_name, ])
    )
  })

  class_metrics <- do.call(rbind, metrics)

  list(
    confusion = cm,
    metrics = class_metrics,
    accuracy = sum(diag(cm)) / sum(cm),
    macro_f1 = mean(class_metrics$F1)
  )
}

# ------------------------------------------------------------
# 5. Experiment A: Claim-only
# ------------------------------------------------------------

cat("Building claim-only features...\n")

claim_features <- fit_text_features(
  train_claim,
  dev_claim
)

claim_model <- fit_binary_model(
  claim_features$train,
  train_data$label
)

claim_probability <- as.numeric(
  predict(
    claim_model,
    newx = claim_features$new,
    s = "lambda.min",
    type = "response"
  )
)

# Fixed threshold of 0.50 for a fair model comparison.
claim_prediction <- ifelse(
  claim_probability >= 0.50,
  "REFUTES",
  "SUPPORTS"
)

claim_result <- evaluate_binary(
  dev_data$label,
  claim_prediction,
  "Claim-only"
)

# ------------------------------------------------------------
# 6. Experiment B: Claim plus evidence
# ------------------------------------------------------------

cat("Building claim-plus-evidence features...\n")

evidence_features <- fit_text_features(
  train_combined,
  dev_combined
)

evidence_model <- fit_binary_model(
  evidence_features$train,
  train_data$label
)

evidence_probability <- as.numeric(
  predict(
    evidence_model,
    newx = evidence_features$new,
    s = "lambda.min",
    type = "response"
  )
)

evidence_prediction <- ifelse(
  evidence_probability >= 0.50,
  "REFUTES",
  "SUPPORTS"
)

evidence_result <- evaluate_binary(
  dev_data$label,
  evidence_prediction,
  "Claim-plus-evidence"
)

# ------------------------------------------------------------
# 7. Save model comparison
# ------------------------------------------------------------

comparison <- data.frame(
  model = c("Claim-only", "Claim-plus-evidence"),
  accuracy = c(
    claim_result$accuracy,
    evidence_result$accuracy
  ),
  macro_f1 = c(
    claim_result$macro_f1,
    evidence_result$macro_f1
  )
)

all_class_metrics <- rbind(
  claim_result$metrics,
  evidence_result$metrics
)

write.csv(
  comparison,
  file.path(report_dir, "s24_repro_evidence_model_comparison.csv"),
  row.names = FALSE
)

write.csv(
  all_class_metrics,
  file.path(report_dir, "s24_repro_evidence_class_metrics.csv"),
  row.names = FALSE
)

write.csv(
  as.data.frame.matrix(claim_result$confusion),
  file.path(report_dir, "s24_repro_claim_only_confusion_matrix.csv")
)

write.csv(
  as.data.frame.matrix(evidence_result$confusion),
  file.path(report_dir, "s24_repro_claim_evidence_confusion_matrix.csv")
)

# ------------------------------------------------------------
# 8. Save example-level evidence report
# ------------------------------------------------------------

example_report <- data.frame(
  id = dev_data$id,
  claim = dev_data$claim,
  evidence_text = dev_data$evidence_text,
  actual_label = dev_data$label,
  claim_only_prediction = claim_prediction,
  claim_only_refutes_score = claim_probability,
  evidence_model_prediction = evidence_prediction,
  evidence_model_refutes_score = evidence_probability,
  stringsAsFactors = FALSE
)

example_report$claim_only_correct <-
  example_report$actual_label ==
  example_report$claim_only_prediction

example_report$evidence_model_correct <-
  example_report$actual_label ==
  example_report$evidence_model_prediction

example_report$comparison <- ifelse(
  example_report$claim_only_correct &
    example_report$evidence_model_correct,
  "Both correct",
  ifelse(
    !example_report$claim_only_correct &
      !example_report$evidence_model_correct,
    "Both incorrect",
    ifelse(
      example_report$evidence_model_correct,
      "Evidence model only correct",
      "Claim-only model only correct"
    )
  )
)

write.csv(
  example_report,
  file.path(report_dir, "s24_repro_claim_evidence_examples.csv"),
  row.names = FALSE
)

# ------------------------------------------------------------
# 9. Save models and feature metadata
# ------------------------------------------------------------

saveRDS(
  list(
    model = claim_model,
    vocabulary = claim_features$vocabulary,
    idf = claim_features$idf,
    threshold = 0.50
  ),
  file.path(model_dir, "claim_only_s24_repro.rds")
)

saveRDS(
  list(
    model = evidence_model,
    vocabulary = evidence_features$vocabulary,
    idf = evidence_features$idf,
    threshold = 0.50
  ),
  file.path(model_dir, "claim_plus_evidence_s24_repro.rds")
)

# ------------------------------------------------------------
# 10. Print results
# ------------------------------------------------------------

cat("\n========== MODEL COMPARISON ==========\n")
print(comparison)

cat("\n========== CLASS METRICS ==========\n")
print(all_class_metrics)

cat("\n========== CLAIM-ONLY CONFUSION MATRIX ==========\n")
print(claim_result$confusion)

cat("\n========== CLAIM-PLUS-EVIDENCE CONFUSION MATRIX ==========\n")
print(evidence_result$confusion)

cat("\nScript 24 completed successfully.\n")
cat("Reports saved in:", report_dir, "\n")


