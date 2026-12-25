
# TruthLens - Inspect Processed Evidence Datasets

library(readr)
library(dplyr)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"

train_path <- file.path(
  project_dir, "data", "processed",
  "fever_train_with_evidence.csv"
)

dev_path <- file.path(
  project_dir, "data", "processed",
  "fever_dev_with_evidence.csv"
)

cat("=== TRAINING DATASET ===\n")

train <- read_csv(train_path, show_col_types = FALSE)

cat("Rows:", nrow(train), "\n")
cat("Columns:", ncol(train), "\n")
cat("\nColumn names:\n")
print(names(train))

cat("\nFirst 3 rows:\n")
print(head(train, 3), width = Inf)

cat("\nLabel distribution:\n")
print(table(train$label, useNA = "ifany"))

cat("\nEvidence status distribution:\n")
print(table(train$evidence_status, useNA = "ifany"))


cat("\n\n=== DEVELOPMENT DATASET ===\n")

dev <- read_csv(dev_path, show_col_types = FALSE)

cat("Rows:", nrow(dev), "\n")
cat("Columns:", ncol(dev), "\n")

cat("\nLabel distribution:\n")
print(table(dev$label, useNA = "ifany"))

cat("\nEvidence status distribution:\n")
print(table(dev$evidence_status, useNA = "ifany"))


cat("\n\n=== MISSING VALUES ===\n")

cat("Training missing values by column:\n")
print(colSums(is.na(train)))

cat("\nDevelopment missing values by column:\n")
print(colSums(is.na(dev)))

cat("\nInspection complete.\n")
