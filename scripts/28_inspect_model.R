
# TruthLens: Inspect the saved classifier
model_path <- "models/claim_only_class_weighted_s21.rds"

if (!file.exists(model_path)) {
  stop("Model file not found. Run this script from the project root.")
}

m <- readRDS(model_path)

cat("MODEL CLASS\n")
print(class(m))

cat("\nMODEL COMPONENTS\n")
print(names(m))

cat("\nGLMNET FIT DIMENSIONS\n")
print(m$glmnet.fit$dim)

cat("\nGLMNET FIT COMPONENTS\n")
print(names(m$glmnet.fit))

cat("\nCOEFFICIENT STRUCTURE\n")
str(m$glmnet.fit$beta, max.level = 2)

cat("\nCOEFFICIENT DIMENSIONS\n")
print(dim(m$glmnet.fit$beta))

cat("\nCOEFFICIENT LENGTH\n")
print(length(m$glmnet.fit$beta))

cat("\nLAMBDA COUNT\n")
print(length(m$lambda))

cat("\nMODEL CLASS NAMES\n")
print(m$glmnet.fit$classnames)

cat("\nINSPECTION COMPLETE\n")
