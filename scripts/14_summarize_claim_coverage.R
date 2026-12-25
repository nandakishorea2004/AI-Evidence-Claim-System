
# TruthLens - Unique Claim Evidence Coverage

library(readr)
library(dplyr)

project_dir <- "C:/Users/NANDAKISHORE/OneDrive/Desktop/AI_Hallucination_Detection"

results <- read_csv(
  file.path(project_dir, "reports/normalized_retrieval_test.csv"),
  show_col_types = FALSE
)

# Each claim may have multiple evidence groups.
# Count a claim as covered if at least one group is complete.
claim_coverage <- results %>%
  group_by(split, id, label) %>%
  summarise(
    total_evidence_groups = n(),
    has_complete_evidence = any(group_complete),
    .groups = "drop"
  )

# Exclude NOT ENOUGH INFO because those claims do not require
# supporting or refuting evidence in the FEVER annotations.
coverage_summary <- claim_coverage %>%
  filter(label != "NOT ENOUGH INFO") %>%
  group_by(split) %>%
  summarise(
    evidence_required_claims = n(),
    claims_with_complete_evidence =
      sum(has_complete_evidence),
    claims_without_complete_evidence =
      sum(!has_complete_evidence),
    coverage_percent =
      round(100 * mean(has_complete_evidence), 2),
    .groups = "drop"
  )

cat("\n=== UNIQUE CLAIM EVIDENCE COVERAGE ===\n")
print(coverage_summary)

write_csv(
  claim_coverage,
  file.path(project_dir, "reports/unique_claim_coverage.csv")
)

write_csv(
  coverage_summary,
  file.path(project_dir, "reports/unique_claim_coverage_summary.csv")
)

cat("\nReports saved in the reports folder.\n")
