suppressPackageStartupMessages({
  library(quanteda)
  library(Matrix)
  library(glmnet)
})

cat("========== TRUTHLENS: TF-IDF vs NLI ==========\n")

# File paths
project_dir <- "C:/Users/NANDAKISHORE/Downloads/AI Hallucination Detection"
nli_dir <- "D:/TruthLens_NLI/scripts"

dev_path <- file.path(
  project_dir, "data/processed/fever_dev_normalized_evidence.csv"
)

model_path <- file.path(
  project_dir, "models/claim_only_s24_repro.rds"
)

nli_path <- file.path(nli_dir, "29_nli_500_predictions.csv")

output_dir <- nli_dir

# Load data and saved model
cat("\nLoading development data...\n")
dev <- read.csv(dev_path, stringsAsFactors = FALSE)

cat("Loading NLI predictions...\n")
nli <- read.csv(nli_path, stringsAsFactors = FALSE)

cat("Loading saved TF-IDF model...\n")
bundle <- readRDS(model_path)

# Match the exact 500 NLI records to the FEVER development data
dev$id <- as.character(dev$id)
nli$id <- as.character(nli$id)

if (anyDuplicated(dev$id)) {
  stop("Duplicate IDs found in development data.")
}

if (anyDuplicated(nli$id)) {
  stop("Duplicate IDs found in NLI predictions.")
}

row_indices <- match(nli$id, dev$id)

if (anyNA(row_indices)) {
  stop("Some NLI IDs could not be found in development data.")
}

matched <- dev[row_indices, ]

if (!all(matched$label == nli$actual)) {
  stop("Actual labels do not match between the two datasets.")
}

if (nrow(nli) != 500) {
  stop("Expected exactly 500 NLI predictions.")
}

cat("Matched records:", nrow(matched), "\n")
cat("Label verification: PASSED\n")

# Reproduce the original TF-IDF preprocessing
make_tokens <- function(text) {
  tokens(
    corpus(text),
    remove_punct = TRUE,
    remove_symbols = TRUE,
    remove_numbers = FALSE
  ) |>
    tokens_tolower()
}

cat("\nBuilding TF-IDF features using saved vocabulary...\n")

new_dfm <- dfm(make_tokens(matched$claim))

new_dfm <- dfm_match(
  new_dfm,
  features = bundle$vocabulary
)

new_matrix <- as(new_dfm, "dgCMatrix")

if (ncol(new_matrix) != length(bundle$idf)) {
  stop("Vocabulary and IDF dimensions do not match.")
}

# Apply saved IDF weights and L2 normalization
weighted <- new_matrix %*%
  Matrix::Diagonal(x = as.numeric(bundle$idf))

norms <- sqrt(rowSums(weighted ^ 2))
norms[norms == 0] <- 1

tfidf_matrix <- Matrix::Diagonal(x = 1 / norms) %*% weighted

# Predict using the original saved classifier
cat("Running saved TF-IDF classifier...\n")

probability <- as.numeric(
  predict(
    bundle$model,
    newx = tfidf_matrix,
    s = "lambda.min",
    type = "response"
  )
)

tfidf_prediction <- ifelse(
  probability >= bundle$threshold,
  "REFUTES",
  "SUPPORTS"
)

# Build paired predictions
results <- data.frame(
  id = nli$id,
  actual = nli$actual,
  tfidf_prediction = tfidf_prediction,
  tfidf_refutes_probability = probability,
  nli_prediction = nli$predicted,
  nli_confidence = nli$confidence,
  stringsAsFactors = FALSE
)

# Evaluation function
calculate_metrics <- function(actual, predicted, model_name) {
  classes <- c("SUPPORTS", "REFUTES")

  cm <- table(
    Actual = factor(actual, levels = classes),
    Predicted = factor(predicted, levels = classes)
  )

  metrics <- do.call(rbind, lapply(classes, function(cl) {
    tp <- cm[cl, cl]
    fp <- sum(cm[, cl]) - tp
    fn <- sum(cm[cl, ]) - tp

    precision <- if ((tp + fp) == 0) 0 else tp / (tp + fp)
    recall <- if ((tp + fn) == 0) 0 else tp / (tp + fn)

    f1 <- if ((precision + recall) == 0) {
      0
    } else {
      2 * precision * recall / (precision + recall)
    }

    data.frame(
      model = model_name,
      class = cl,
      precision = precision,
      recall = recall,
      F1 = f1,
      support = sum(actual == cl)
    )
  }))

  accuracy <- mean(actual == predicted)
  macro_f1 <- mean(metrics$F1)

  list(
    metrics = metrics,
    confusion = cm,
    accuracy = accuracy,
    macro_f1 = macro_f1
  )
}

tfidf_eval <- calculate_metrics(
  results$actual,
  results$tfidf_prediction,
  "TF-IDF"
)

nli_eval <- calculate_metrics(
  results$actual,
  results$nli_prediction,
  "NLI"
)

# Compare results
comparison <- data.frame(
  model = c("TF-IDF", "NLI"),
  accuracy = c(tfidf_eval$accuracy, nli_eval$accuracy),
  macro_f1 = c(tfidf_eval$macro_f1, nli_eval$macro_f1)
)

class_metrics <- rbind(
  tfidf_eval$metrics,
  nli_eval$metrics
)

# Save reports
write.csv(
  results,
  file.path(output_dir, "30_same500_predictions.csv"),
  row.names = FALSE
)

write.csv(
  comparison,
  file.path(output_dir, "30_same500_model_comparison.csv"),
  row.names = FALSE
)

write.csv(
  class_metrics,
  file.path(output_dir, "30_same500_class_metrics.csv"),
  row.names = FALSE
)

write.csv(
  as.data.frame.matrix(tfidf_eval$confusion),
  file.path(output_dir, "30_same500_tfidf_confusion.csv")
)

write.csv(
  as.data.frame.matrix(nli_eval$confusion),
  file.path(output_dir, "30_same500_nli_confusion.csv")
)

# Paired correctness analysis
results$tfidf_correct <- results$actual == results$tfidf_prediction
results$nli_correct <- results$actual == results$nli_prediction

paired <- data.frame(
  outcome = c(
    "Both correct",
    "Both incorrect",
    "TF-IDF only correct",
    "NLI only correct"
  ),
  count = c(
    sum(results$tfidf_correct & results$nli_correct),
    sum(!results$tfidf_correct & !results$nli_correct),
    sum(results$tfidf_correct & !results$nli_correct),
    sum(!results$tfidf_correct & results$nli_correct)
  )
)

write.csv(
  paired,
  file.path(output_dir, "30_same500_paired_analysis.csv"),
  row.names = FALSE
)

# Print results
cat("\n========== MODEL COMPARISON ==========\n")
print(comparison, row.names = FALSE)

cat("\n========== CLASS METRICS ==========\n")
print(class_metrics, row.names = FALSE)

cat("\n========== TF-IDF CONFUSION MATRIX ==========\n")
print(tfidf_eval$confusion)

cat("\n========== NLI CONFUSION MATRIX ==========\n")
print(nli_eval$confusion)

cat("\n========== PAIRED CORRECTNESS ==========\n")
print(paired, row.names = FALSE)

cat("\nAll reports saved to:", output_dir, "\n")
