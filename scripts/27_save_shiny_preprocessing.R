
# ============================================================
# TruthLens
# Script 27: Save preprocessing metadata for Shiny
# ============================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(quanteda)
  library(Matrix)
})

train_file <- "data/processed/fever_train_normalized_evidence.csv"
model_file <- "models/claim_only_class_weighted_s21.rds"
output_file <- "models/shiny_preprocessing_s21.rds"

if (!file.exists(train_file)) {
  stop("Training dataset not found: ", train_file)
}

if (!file.exists(model_file)) {
  stop("Model not found: ", model_file)
}

cat("Loading training data...\n")

data <- read.csv(
  train_file,
  stringsAsFactors = FALSE,
  check.names = FALSE
)

required_columns <- c(
  "claim", "label", "evidence_status",
  "evidence_group_complete"
)

if (!all(required_columns %in% names(data))) {
  stop("The training data is missing required columns.")
}

valid_labels <- c("SUPPORTS", "REFUTES")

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
  stop("No eligible training claims found.")
}

cat("Eligible training claims:", nrow(data), "\n")
print(table(data$label))

cat("Rebuilding training vocabulary...\n")

train_tokens <- tokens(
  corpus(data$claim),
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

train_counts <- as(train_dfm, "dgCMatrix")

document_frequency <- Matrix::colSums(train_counts > 0)

idf <- log(
  (nrow(train_counts) + 1) /
    (document_frequency + 1)
) + 1

model <- readRDS(model_file)

# Get the actual number of input features used by glmnet.

expected_features <- model$glmnet.fit$dim[1]

cat("Model input features:", expected_features, "\n")
cat("Rebuilt vocabulary features:", length(vocabulary), "\n")

if (length(vocabulary) != expected_features) {
  stop(
    "Vocabulary/model feature mismatch. Vocabulary has ",
    length(vocabulary), " features; model expects ",
    expected_features, "."
  )
}


cat("Model input features:", expected_features, "\n")
cat("Rebuilt vocabulary features:", length(vocabulary), "\n")

if (length(vocabulary) != expected_features) {
  stop(
    "Vocabulary/model feature mismatch. Vocabulary has ",
    length(vocabulary), " features; model expects ",
    expected_features, ". Do not use this metadata."
  )
}

metadata <- list(
  vocabulary = vocabulary,
  idf = as.numeric(idf),
  training_rows = nrow(data),
  feature_count = length(vocabulary),
  model_file = model_file,
  tokenizer = list(
    remove_punct = TRUE,
    remove_symbols = TRUE,
    remove_numbers = FALSE,
    split_hyphens = TRUE
  ),
  normalization = "L2 row normalization"
)

saveRDS(metadata, output_file)

cat("\nPreprocessing metadata saved to:", output_file, "\n")
cat("Vocabulary size:", length(vocabulary), "\n")
cat("IDF length:", length(idf), "\n")
cat("Model expected features:", expected_features, "\n")
cat("\nScript 27 completed successfully.\n")
