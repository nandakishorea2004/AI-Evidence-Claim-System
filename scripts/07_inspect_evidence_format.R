
library(jsonlite)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"

# Read one FEVER training example
train_con <- file(
  file.path(project_dir, "data/train.jsonl"),
  open = "r",
  encoding = "UTF-8"
)
on.exit(close(train_con), add = TRUE)

first_line <- readLines(train_con, n = 1, warn = FALSE)
claim_record <- fromJSON(first_line, simplifyVector = FALSE)
close(train_con)

cat("=== FEVER CLAIM ===\n")
cat("ID:", claim_record$id, "\n")
cat("Claim:", claim_record$claim, "\n")
cat("Label:", claim_record$label, "\n")

cat("\n=== EVIDENCE ANNOTATION ===\n")
print(str(claim_record$evidence, max.level = 4))

# Read the first non-empty Wikipedia record
evidence_path <- "D:/TruthLens_Evidence/wiki_evidence.jsonl"

wiki_con <- file(evidence_path, open = "r", encoding = "UTF-8")
wiki_record <- NULL

repeat {
  wiki_line <- readLines(wiki_con, n = 1, warn = FALSE)
  if (length(wiki_line) == 0) break
  if (!nzchar(trimws(wiki_line))) next

  wiki_record <- fromJSON(wiki_line, simplifyVector = FALSE)
  break
}

close(wiki_con)

cat("\n=== WIKIPEDIA RECORD ===\n")
cat("Page ID:", wiki_record$id, "\n")
cat("Text preview:\n")
cat(substr(wiki_record$text, 1, 250), "\n")

cat("\nLines structure:\n")
cat("Type:", typeof(wiki_record$lines), "\n")
cat("First lines preview:\n")
cat(substr(wiki_record$lines, 1, 500), "\n")
