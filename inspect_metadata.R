x <- readRDS("models/shiny_preprocessing_s21.rds")

cat("Feature count:", x$feature_count, "\n")
cat("Vocabulary size:", length(x$vocabulary), "\n")
cat("Training rows:", x$training_rows, "\n")
cat("Model file:", x$model_file, "\n")
cat("Tokenizer:", x$tokenizer, "\n")
cat("Normalization:", x$normalization, "\n")
