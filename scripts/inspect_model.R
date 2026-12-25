
model_path <- "models/claim_only_class_weighted_s21.rds"

cat("=== TRUTHLENS MODEL INSPECTION ===\n")

# Check file
cat("File exists:", file.exists(model_path), "\n")

cat("File size:",
    round(file.info(model_path)$size / 1024^2, 2),
    "MB\n")

# Inspect binary signature
con <- file(model_path, "rb")
signature <- readBin(con, "raw", n = 16)
close(con)

cat("\nBinary signature:\n")
print(signature)

# Try loading model
cat("\nAttempting to load model...\n")

model <- tryCatch(
  readRDS(model_path),
  error = function(e) {
    cat("ERROR:", conditionMessage(e), "\n")
    NULL
  }
)

# Inspect model
if (!is.null(model)) {

  cat("\nMODEL CLASS:\n")
  print(class(model))

  cat("\nMODEL COMPONENTS:\n")
  print(names(model))

  cat("\nGLMNET MODEL CLASSES:\n")
  print(model$glmnet.fit$classnames)

  cat("\nMODEL DIMENSIONS:\n")
  print(model$glmnet.fit$dim)

  cat("\nLAMBDA MIN:\n")
  print(model$lambda.min)

  cat("\nLAMBDA 1SE:\n")
  print(model$lambda.1se)

  cat("\nMODEL INSPECTION SUCCESSFUL!\n")

} else {

  cat("\nMODEL COULD NOT BE LOADED.\n")
}
