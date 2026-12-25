model_path <- "models/claim_only_s24_repro.rds"

cat("Loading claim-only model...\n")

model <- readRDS(model_path)

cat("\n========== MODEL STRUCTURE ==========\n")
print(class(model))

cat("\n========== TOP-LEVEL COMPONENTS ==========\n")
print(names(model))

cat("\n========== MODEL OBJECT SUMMARY ==========\n")
str(model, max.level = 2, list.len = 20)
