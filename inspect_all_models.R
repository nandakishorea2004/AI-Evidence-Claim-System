files <- list.files("models", pattern = "\\.(rds|RData|rda)$", full.names = TRUE, ignore.case = TRUE)

for (f in files) {
  cat("\n====================================\n")
  cat("FILE:", basename(f), "\n")

  tryCatch({
    x <- readRDS(f)
    cat("STATUS: READABLE\n")
    cat("CLASS:", paste(class(x), collapse = ", "), "\n")
    cat("OBJECT NAMES:", paste(names(x), collapse = ", "), "\n")
  }, error = function(e) {
    cat("STATUS: FAILED\n")
    cat("ERROR:", conditionMessage(e), "\n")
  })
}
