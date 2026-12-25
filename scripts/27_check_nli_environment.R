packages <- c("reticulate", "httr2", "jsonlite", "quanteda", "glmnet")

cat("\n========== R PACKAGE CHECK ==========\n")

for (p in packages) {
  cat(
    p, ":",
    if (requireNamespace(p, quietly = TRUE)) {
      "INSTALLED"
    } else {
      "NOT INSTALLED"
    },
    "\n"
  )
}

cat("\n========== PYTHON CHECK ==========\n")

if (requireNamespace("reticulate", quietly = TRUE)) {

  print(reticulate::py_config())

  modules <- c("torch", "transformers", "numpy")

  for (m in modules) {
    cat(
      m, ":",
      if (reticulate::py_module_available(m)) {
        "AVAILABLE"
      } else {
        "NOT AVAILABLE"
      },
      "\n"
    )
  }

} else {
  cat("Reticulate is not installed. Python integration has not been configured.\n")
}

cat("\nENVIRONMENT CHECK COMPLETED\n")
