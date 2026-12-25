
# ============================================================
# SCRIPT 22: THRESHOLD TUNING AND MODEL SELECTION
# Project: TruthLens - AI Hallucination Detection
# ============================================================

suppressPackageStartupMessages({
  library(quanteda)
  library(Matrix)
  library(glmnet)
})

set.seed(42)

# ------------------------------------------------------------
# 1. Project paths
# ------------------------------------------------------------

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"

train_file <- file.path(
  project_dir, "data/processed",
  "fever_train_normalized_evidence.csv"
)

dev_file <- file.path(
  project_dir, "data/processed",
  "fever_dev_normalized_evidence.csv"
)

report_dir <- file.path(project_dir, "reports")
model_dir <- file.path(project_dir, "models")

dir.create(report_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(model_dir, recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------
# 2. Load and filter data
# ------------------------------------------------------------

train_data <- read.csv(
  train_file, stringsAsFactors = FALSE
)

dev_data <- read.csv(
  dev_file, stringsAsFactors = FALSE
)

train_data <- train_data[
  train_data$label %in% c("SUPPORTS", "REFUTES") &
    train_data$evidence_group_complete %in% TRUE,
]

dev_data <- dev_data[
  dev_data$label %in% c("SUPPORTS", "REFUTES") &
    dev_data$evidence_group_complete %in% TRUE,
]

train_data$claim[is.na(train_data$claim)] <- ""
dev_data$claim[is.na(dev_data$claim)] <- ""

cat("Training records:", nrow(train_data), "\n")
cat("Development records:", nrow(dev_data), "\n")

# ------------------------------------------------------------
# 3. Stratified train/validation split
# ------------------------------------------------------------

supports_idx <- which(train_data$label == "SUPPORTS")
refutes_idx <- which(train_data$label == "REFUTES")

inner_train_idx <- c(
  sample(supports_idx, floor(0.80 * length(supports_idx))),
  sample(refutes_idx, floor(0.80 * length(refutes_idx)))
)

inner_train_idx <- sort(inner_train_idx)
validation_idx <- setdiff(seq_len(nrow(train_data)), inner_train_idx)

inner_train <- train_data[inner_train_idx, ]
validation <- train_data[validation_idx, ]

cat("Inner training records:", nrow(inner_train), "\n")
cat("Validation records:", nrow(validation), "\n")

# ------------------------------------------------------------
# 4. Text preprocessing function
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

# ------------------------------------------------------------
# 5. Create sparse TF-IDF features
# Fit vocabulary and IDF on inner training data only
# ------------------------------------------------------------

train_tokens <- make_tokens(inner_train$claim)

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

validation_dfm <- dfm(make_tokens(validation$claim))
validation_dfm <- dfm_match(
  validation_dfm, features = vocabulary
)

dev_dfm <- dfm(make_tokens(dev_data$claim))
dev_dfm <- dfm_match(
  dev_dfm, features = vocabulary
)

# TF-IDF weights learned from inner training data only
train_matrix <- as(train_dfm, "dgCMatrix")
validation_matrix <- as(validation_dfm, "dgCMatrix")
dev_matrix <- as(dev_dfm, "dgCMatrix")

idf <- log(
  (ndoc(train_dfm) + 1) /
    (colSums(train_matrix != 0) + 1)
) + 1

apply_tfidf <- function(x, idf) {
  weighted <- x %*% Diagonal(x = as.numeric(idf))
  row_norms <- sqrt(rowSums(weighted ^ 2))
  row_norms[row_norms == 0] <- 1

  Diagonal(x = 1 / row_norms) %*% weighted
}

train_matrix <- apply_tfidf(train_matrix, idf)
validation_matrix <- apply_tfidf(validation_matrix, idf)
dev_matrix <- apply_tfidf(dev_matrix, idf)

# ------------------------------------------------------------
# 6. Train class-weighted model on inner training data
# ------------------------------------------------------------

y_train <- factor(
  inner_train$label,
  levels = c("SUPPORTS", "REFUTES")
)

class_counts <- table(y_train)
class_weights <- length(y_train) /
  (length(class_counts) * as.numeric(class_counts))

names(class_weights) <- names(class_counts)

observation_weights <- class_weights[as.character(y_train)]

cat("Class weights:\n")
print(class_weights)

model <- cv.glmnet(
  x = train_matrix,
  y = y_train,
  family = "binomial",
  alpha = 0,
  weights = observation_weights,
  type.measure = "deviance",
  nfolds = 3,
  lambda = 10^seq(-5, 1, length.out = 30),
  standardize = FALSE,
  maxit = 100000
)

# ------------------------------------------------------------
# 7. Select REFUTES threshold on validation data
# ------------------------------------------------------------

validation_probability <- as.numeric(
  predict(
    model,
    newx = validation_matrix,
    s = "lambda.min",
    type = "response"
  )
)

validation_actual <- validation$label == "REFUTES"

thresholds <- seq(0.20, 0.80, by = 0.05)

evaluate_threshold <- function(probability, actual, threshold) {
  predicted <- probability >= threshold

  tp <- sum(predicted & actual)
  tn <- sum(!predicted & !actual)
  fp <- sum(predicted & !actual)
  fn <- sum(!predicted & actual)

  precision <- if ((tp + fp) > 0) tp / (tp + fp) else 0
  recall <- if ((tp + fn) > 0) tp / (tp + fn) else 0
  f1 <- if ((precision + recall) > 0) {
    2 * precision * recall / (precision + recall)
  } else {
    0
  }

  accuracy <- (tp + tn) / length(actual)

  data.frame(
    threshold = threshold,
    accuracy = accuracy,
    refutes_precision = precision,
    refutes_recall = recall,
    refutes_f1 = f1,
    macro_f1 = NA_real_,
    TP = tp, TN = tn, FP = fp, FN = fn
  )
}

validation_results <- do.call(
  rbind,
  lapply(thresholds, function(threshold) {
    evaluate_threshold(
      validation_probability,
      validation_actual,
      threshold
    )
  })
)

# For binary classification, calculate SUPPORTS F1 too.
validation_results$macro_f1 <- vapply(
  seq_len(nrow(validation_results)),
  function(i) {
    row <- validation_results[i, ]

    supports_precision <- if ((row$TN + row$FN) > 0) {
      row$TN / (row$TN + row$FN)
    } else 0

    supports_recall <- if ((row$TN + row$FP) > 0) {
      row$TN / (row$TN + row$FP)
    } else 0

    supports_f1 <- if (
      supports_precision + supports_recall > 0
    ) {
      2 * supports_precision * supports_recall /
        (supports_precision + supports_recall)
    } else 0

    (supports_f1 + row$refutes_f1) / 2
  },
  numeric(1)
)

write.csv(
  validation_results,
  file.path(report_dir, "threshold_validation_results.csv"),
  row.names = FALSE
)

# Select threshold with best validation macro-F1.
# If tied, choose the threshold closest to 0.50.
best_rows <- which(
  validation_results$macro_f1 ==
    max(validation_results$macro_f1)
)

best_row <- best_rows[
  which.min(abs(validation_results$threshold[best_rows] - 0.50))
]

best_threshold <- validation_results$threshold[best_row]

cat("\nSelected threshold:", best_threshold, "\n")
cat("Validation macro-F1:",
    validation_results$macro_f1[best_row], "\n")

# ------------------------------------------------------------
# 8. Refit using all training records
# Keep vocabulary/IDF learned from inner training to avoid
# using development labels or text to select the threshold.
# ------------------------------------------------------------

all_train_tokens <- make_tokens(train_data$claim)
all_train_dfm <- dfm(all_train_tokens)
all_train_dfm <- dfm_match(
  all_train_dfm, features = vocabulary
)

all_train_matrix <- as(all_train_dfm, "dgCMatrix")
all_train_matrix <- apply_tfidf(all_train_matrix, idf)

y_all <- factor(
  train_data$label,
  levels = c("SUPPORTS", "REFUTES")
)

all_counts <- table(y_all)
all_class_weights <- length(y_all) /
  (length(all_counts) * as.numeric(all_counts))
names(all_class_weights) <- names(all_counts)

all_observation_weights <- all_class_weights[as.character(y_all)]

final_model <- cv.glmnet(
  x = all_train_matrix,
  y = y_all,
  family = "binomial",
  alpha = 0,
  weights = all_observation_weights,
  type.measure = "deviance",
  nfolds = 3,
  lambda = 10^seq(-5, 1, length.out = 30),
  standardize = FALSE,
  maxit = 100000
)

# ------------------------------------------------------------
# 9. Evaluate once on development set
# ------------------------------------------------------------

dev_probability <- as.numeric(
  predict(
    final_model,
    newx = dev_matrix,
    s = "lambda.min",
    type = "response"
  )
)

dev_results <- evaluate_threshold(
  dev_probability,
  dev_data$label == "REFUTES",
  best_threshold
)

dev_results$selected_threshold <- best_threshold

write.csv(
  dev_results,
  file.path(report_dir, "threshold_final_dev_metrics.csv"),
  row.names = FALSE
)

dev_predictions <- ifelse(
  dev_probability >= best_threshold,
  "REFUTES",
  "SUPPORTS"
)

confusion <- table(
  Actual = factor(
    dev_data$label,
    levels = c("SUPPORTS", "REFUTES")
  ),
  Predicted = factor(
    dev_predictions,
    levels = c("SUPPORTS", "REFUTES")
  )
)

write.csv(
  as.data.frame.matrix(confusion),
  file.path(report_dir, "threshold_final_dev_confusion_matrix.csv")
)

saveRDS(
  list(
    model = final_model,
    vocabulary = vocabulary,
    idf = idf,
    threshold = best_threshold,
    classes = c("SUPPORTS", "REFUTES")
  ),
  file.path(model_dir, "claim_only_threshold_tuned_s22.rds")
)

cat("\nFinal development-set metrics:\n")
print(dev_results)
cat("\nConfusion matrix:\n")
print(confusion)

cat("\nScript 22 completed successfully.\n")
