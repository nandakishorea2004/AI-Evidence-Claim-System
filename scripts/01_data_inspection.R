
library(jsonlite)
library(dplyr)
library(ggplot2)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"
setwd(project_dir)

# Load the two validated JSONL files
train_data <- stream_in(
  file("data/train.jsonl", open = "r"),
  verbose = FALSE
)

dev_data <- stream_in(
  file("data/dev.jsonl", open = "r"),
  verbose = FALSE
)

# 1. Dataset dimensions
cat("\n--- DATASET DIMENSIONS ---\n")
cat("Training:", nrow(train_data), "rows\n")
cat("Development:", nrow(dev_data), "rows\n")

# 2. Inspect columns and sample records
cat("\n--- COLUMN NAMES ---\n")
print(names(train_data))

cat("\n--- FIRST FIVE CLAIMS ---\n")
print(
  head(
    train_data[, c("id", "label", "claim")],
    5
  )
)

# 3. Label distribution
cat("\n--- TRAINING LABEL DISTRIBUTION ---\n")
print(table(train_data$label, useNA = "ifany"))

cat("\n--- DEVELOPMENT LABEL DISTRIBUTION ---\n")
print(table(dev_data$label, useNA = "ifany"))

# 4. Missing values
cat("\n--- MISSING VALUES: TRAINING ---\n")
print(colSums(is.na(train_data)))

cat("\n--- MISSING VALUES: DEVELOPMENT ---\n")
print(colSums(is.na(dev_data)))

# 5. Duplicate IDs
cat("\n--- DUPLICATE IDS ---\n")
cat("Training:", sum(duplicated(train_data$id)), "\n")
cat("Development:", sum(duplicated(dev_data$id)), "\n")

# 6. Claim length analysis
train_data$claim_length <- nchar(
  as.character(train_data$claim),
  type = "chars"
)

cat("\n--- CLAIM LENGTH SUMMARY ---\n")
print(summary(train_data$claim_length))

# 7. Plot label distribution
label_counts <- as.data.frame(
  table(train_data$label, useNA = "ifany")
)

names(label_counts) <- c("Label", "Count")

p <- ggplot(label_counts, aes(x = Label, y = Count)) +
  geom_col() +
  labs(
    title = "FEVER Training Data: Label Distribution",
    x = "Verification Label",
    y = "Number of Claims"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(
      angle = 15,
      hjust = 1
    )
  )

print(p)

dir.create("reports", showWarnings = FALSE)

ggsave(
  "reports/label_distribution.png",
  plot = p,
  width = 8,
  height = 5
)

cat("\nInspection completed. Chart saved to reports/label_distribution.png\n")
