suppressPackageStartupMessages({
  library(shiny)
  library(quanteda)
  library(Matrix)
  library(glmnet)
  library(jsonlite)
})

PROJECT <- "C:/Users/NANDAKISHORE/Downloads/AI Hallucination Detection"
OUT <- "D:/TruthLens_NLI/scripts"

PYTHON <- "D:/TruthLens_NLI/venv/Scripts/python.exe"
PYTHON_SCRIPT <- file.path(OUT, "45_nli_predict_one.py")

TFIDF_PATH <- file.path(OUT, "37B_hybrid_claim_only_model.rds")
HYBRID_PATH <- file.path(OUT, "41_hybrid_model_with_threshold.rds")

required_files <- c(PYTHON, PYTHON_SCRIPT, TFIDF_PATH, HYBRID_PATH)
if (!all(file.exists(required_files))) {
  stop("One or more model or Python files are missing.")
}

cat("Loading TruthLens models...\n")

tfidf_bundle <- readRDS(TFIDF_PATH)
hybrid_bundle <- readRDS(HYBRID_PATH)

vocabulary <- tfidf_bundle$vocabulary
idf <- tfidf_bundle$idf
hybrid_threshold <- hybrid_bundle$threshold

cat("TF-IDF vocabulary:", length(vocabulary), "\n")
cat("Hybrid threshold:", hybrid_threshold, "\n")

make_claim_features <- function(claim) {
  tok <- quanteda::tokens(
    quanteda::corpus(claim),
    remove_punct = TRUE,
    remove_symbols = TRUE,
    remove_numbers = FALSE
  ) |>
    quanteda::tokens_tolower()

  x <- quanteda::dfm(tok)
  x <- quanteda::dfm_match(x, features = vocabulary)
  x <- methods::as(x, "dgCMatrix")

  weighted <- x %*% Matrix::Diagonal(x = as.numeric(idf))
  norms <- sqrt(Matrix::rowSums(weighted ^ 2))
  norms[norms == 0] <- 1

  Matrix::Diagonal(x = 1 / as.numeric(norms)) %*% weighted
}

run_nli <- function(claim, evidence) {
  dir.create("D:/TruthLens_NLI/temp", showWarnings = FALSE)

  input_file <- tempfile(
    pattern = "truthlens_input_",
    tmpdir = "D:/TruthLens_NLI/temp",
    fileext = ".json"
  )

  output_file <- tempfile(
    pattern = "truthlens_output_",
    tmpdir = "D:/TruthLens_NLI/temp",
    fileext = ".json"
  )

  on.exit(unlink(c(input_file, output_file)), add = TRUE)

  jsonlite::write_json(
    list(claim = claim, evidence = evidence),
    input_file,
    auto_unbox = TRUE
  )

  result <- system2(
  command = PYTHON,
  args = c(
    shQuote(PYTHON_SCRIPT),
    shQuote(input_file),
    shQuote(output_file)
  ),
  stdout = TRUE,
  stderr = TRUE
)

  status <- attr(result, "status")
  if (!is.null(status) && status != 0) {
    stop(paste(result, collapse = "\n"))
  }

  if (!file.exists(output_file)) {
    stop(paste("NLI inference did not produce output:", paste(result, collapse = "\n")))
  }

  jsonlite::fromJSON(output_file)
}

verify_claim <- function(claim, evidence) {
  tfidf_features <- make_claim_features(claim)

  tfidf_probability <- as.numeric(
    predict(
      tfidf_bundle$model,
      newx = tfidf_features,
      s = "lambda.min",
      type = "response"
    )
  )

  nli <- run_nli(claim, evidence)

  hybrid_input <- data.frame(
    tfidf_refutes_probability = tfidf_probability,
    contradiction_probability = nli$contradiction_probability,
    neutral_probability = nli$neutral_probability
  )

  hybrid_probability <- as.numeric(
    predict(
      hybrid_bundle$model,
      newdata = hybrid_input,
      type = "response"
    )
  )

  prediction <- if (hybrid_probability >= hybrid_threshold) {
    "REFUTES"
  } else {
    "SUPPORTS"
  }

  confidence <- if (prediction == "REFUTES") {
    hybrid_probability
  } else {
    1 - hybrid_probability
  }

  list(
    prediction = prediction,
    confidence = confidence,
    tfidf_refutes = tfidf_probability,
    nli = nli,
    hybrid_refutes = hybrid_probability,
    needs_review = confidence < 0.80
  )
}

ui <- fluidPage(
  titlePanel("TruthLens — AI Claim Verification"),

  tags$style(HTML("
    body { background: #f5f7fb; }
    .main-panel { background: white; padding: 25px;
                  border-radius: 12px; margin-top: 15px; }
    .result-title { font-size: 25px; font-weight: bold; }
    .metric { padding: 12px; background: #f1f4f9;
              border-radius: 8px; margin-bottom: 10px; }
    .small-note { color: #626b78; font-size: 13px; }
  ")),

  div(
    class = "main-panel",
    h3("Verify a factual claim"),
    p("Enter a claim and the evidence passage you want to check."),

    textAreaInput(
      "claim",
      "Claim",
      rows = 3,
      placeholder = "Example: Charles Manson was a former cult leader."
    ),

    textAreaInput(
      "evidence",
      "Evidence",
      rows = 5,
      placeholder = "Paste the evidence passage here..."
    ),

    actionButton(
      "analyze",
      "Analyze claim",
      class = "btn-primary"
    ),

    actionButton(
      "clear",
      "Clear",
      class = "btn-default"
    ),

    tags$hr(),
    uiOutput("result")
  ),

  div(
    class = "main-panel",
    h4("About TruthLens"),
    p("TruthLens combines a TF-IDF logistic regression model with a Natural Language Inference (NLI) transformer through a hybrid logistic regression classifier."),
    p("The NLI model evaluates the relationship between the supplied evidence and claim. The hybrid model combines its probabilities with the TF-IDF prediction."),
    p(class = "small-note",
      "This prototype requires manually supplied evidence. It does not retrieve sources from the internet. Its current evaluated task is binary SUPPORTS/REFUTES classification on complete-evidence FEVER records; it is not a validated three-class verification system."
    ),
    p(class = "small-note",
      "The 80% review indicator is a prototype policy, not a clinically or independently validated confidence guarantee. Model confidence is not proof of factual correctness."
    )
  )
)

server <- function(input, output, session) {
  result <- eventReactive(input$analyze, {
    req(input$claim, input$evidence)

    claim <- trimws(input$claim)
    evidence <- trimws(input$evidence)

    shiny::validate(
  shiny::need(nzchar(claim), "Please enter a claim."),
  shiny::need(nzchar(evidence), "Please enter evidence.")
)

    withProgress(message = "Analyzing claim...", value = 0, {
      incProgress(0.2, detail = "Preparing TF-IDF features")
      answer <- verify_claim(claim, evidence)
      incProgress(0.8, detail = "Combining model predictions")
      answer
    })
  })

  observeEvent(input$clear, {
    updateTextAreaInput(session, "claim", value = "")
    updateTextAreaInput(session, "evidence", value = "")
  })

  output$result <- renderUI({
    answer <- result()
    req(answer)

    prediction_color <- if (answer$prediction == "SUPPORTS") {
      "#16834a"
    } else {
      "#c0392b"
    }

    tagList(
      h3("Verification result"),
      div(
        class = "result-title",
        style = paste0("color:", prediction_color),
        answer$prediction
      ),

      div(
        class = "metric",
        strong("Hybrid confidence: "),
        paste0(round(answer$confidence * 100, 2), "%")
      ),

      if (answer$needs_review) {
        div(
          class = "alert alert-warning",
          strong("Human review recommended: "),
          "The model confidence is below the prototype's 80% review threshold."
        )
      } else {
        div(
          class = "alert alert-info",
          "The model confidence is at or above the prototype's 80% review threshold. This does not guarantee correctness."
        )
      },

      h4("Model probabilities"),
      div(
        class = "metric",
        strong("TF-IDF — REFUTES: "),
        paste0(round(answer$tfidf_refutes * 100, 2), "%")
      ),
      div(
        class = "metric",
        strong("NLI — Contradiction: "),
        paste0(round(answer$nli$contradiction_probability * 100, 2), "%")
      ),
      div(
        class = "metric",
        strong("NLI — Entailment: "),
        paste0(round(answer$nli$entailment_probability * 100, 2), "%")
      ),
      div(
        class = "metric",
        strong("NLI — Neutral: "),
        paste0(round(answer$nli$neutral_probability * 100, 2), "%")
      ),

      p(
        class = "small-note",
        paste("NLI's individual prediction:", answer$nli$nli_prediction)
      )
    )
  })
}

shinyApp(ui = ui, server = server)