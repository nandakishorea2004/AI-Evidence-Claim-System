suppressPackageStartupMessages({
  library(shiny)
  library(quanteda)
  library(Matrix)
  library(glmnet)
  library(jsonlite)
})

PROJECT <- "C:/Users/NANDAKISHORE/Downloads/AI Hallucination Detection"
OUT <- "D:/TruthLens_NLI/scripts"
TEMP <- "D:/TruthLens_NLI/temp"

PYTHON <- "D:/TruthLens_NLI/venv/Scripts/python.exe"
PYTHON_SCRIPT <- file.path(OUT, "46_retrieve_and_nli.py")

TFIDF_PATH <- file.path(OUT, "37B_hybrid_claim_only_model.rds")
HYBRID_PATH <- file.path(OUT, "41_hybrid_model_with_threshold.rds")

required_files <- c(
  PYTHON, PYTHON_SCRIPT, TFIDF_PATH, HYBRID_PATH
)

if (!all(file.exists(required_files))) {
  stop("A required Python, retrieval, or model file is missing.")
}

dir.create(TEMP, recursive = TRUE, showWarnings = FALSE)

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

retrieve_evidence <- function(claim) {

  input_file <- tempfile(
    pattern = "truthlens_input_",
    tmpdir = TEMP,
    fileext = ".json"
  )

  output_file <- tempfile(
    pattern = "truthlens_output_",
    tmpdir = TEMP,
    fileext = ".json"
  )

  on.exit(unlink(c(input_file, output_file)), add = TRUE)

  jsonlite::write_json(
    list(claim = claim),
    input_file,
    auto_unbox = TRUE
  )

  process_output <- system2(
    command = PYTHON,
    args = c(
      shQuote(PYTHON_SCRIPT),
      shQuote(input_file),
      shQuote(output_file)
    ),
    stdout = TRUE,
    stderr = TRUE
  )

  status_code <- attr(process_output, "status")

  if (!is.null(status_code) && status_code != 0) {
    stop(paste(process_output, collapse = "\n"))
  }

  if (!file.exists(output_file)) {
    stop(paste(
      "Evidence retrieval failed:",
      paste(process_output, collapse = "\n")
    ))
  }

  jsonlite::fromJSON(output_file, simplifyVector = FALSE)
}

verify_claim <- function(claim) {

  cat("Retrieving evidence...\n")

  retrieval <- retrieve_evidence(claim)

  if (identical(retrieval$status, "insufficient_evidence")) {
    return(list(
      status = "insufficient_evidence",
      message = retrieval$message
    ))
  }

  evidence <- retrieval$selected_evidence

  if (is.null(evidence) || is.null(evidence$evidence)) {
    return(list(
      status = "insufficient_evidence",
      message = "No usable evidence passage was returned."
    ))
  }

  tfidf_features <- make_claim_features(claim)

  tfidf_probability <- as.numeric(
    predict(
      tfidf_bundle$model,
      newx = tfidf_features,
      s = "lambda.min",
      type = "response"
    )
  )

  hybrid_input <- data.frame(
    tfidf_refutes_probability = tfidf_probability,
    contradiction_probability =
      as.numeric(evidence$contradiction_probability),
    neutral_probability =
      as.numeric(evidence$neutral_probability)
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
    status = "evidence_found",
    prediction = prediction,
    confidence = confidence,
    tfidf_refutes = tfidf_probability,
    hybrid_refutes = hybrid_probability,
    evidence = evidence$evidence,
    source_title = evidence$title,
    source_url = evidence$url,
    nli_prediction = evidence$nli_prediction,
    contradiction_probability =
      as.numeric(evidence$contradiction_probability),
    entailment_probability =
      as.numeric(evidence$entailment_probability),
    neutral_probability =
      as.numeric(evidence$neutral_probability),
    needs_review = confidence < 0.80
  )
}

ui <- fluidPage(

  titlePanel("TruthLens - AI Claim Verification"),

  tags$style(HTML("
    body {
      background: #f5f7fb;
    }
    .main-panel {
      background: white;
      padding: 25px;
      border-radius: 12px;
      margin-top: 15px;
    }
    .result-title {
      font-size: 27px;
      font-weight: bold;
    }
    .metric {
      padding: 12px;
      background: #f1f4f9;
      border-radius: 8px;
      margin-bottom: 10px;
    }
    .evidence-box {
      background: #f8fafc;
      padding: 16px;
      border-left: 4px solid #3578c8;
      border-radius: 6px;
      white-space: pre-wrap;
      line-height: 1.6;
    }
    .small-note {
      color: #626b78;
      font-size: 13px;
    }
  ")),

  div(
    class = "main-panel",

    h3("Verify a factual claim"),

    p("Enter a claim. TruthLens will automatically search for evidence."),

    textAreaInput(
      "claim",
      "Your claim",
      rows = 3,
      placeholder = "Example: Paris is the capital of Germany."
    ),

    actionButton(
      "analyze",
      "Retrieve evidence and verify",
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

    p(
      "TruthLens combines claim-based TF-IDF classification, ",
      "Wikipedia evidence retrieval, Natural Language Inference ",
      "and a hybrid logistic regression classifier."
    ),

    p(
      "The retrieved evidence is compared with the claim before ",
      "the hybrid model produces a SUPPORTS or REFUTES prediction."
    ),

    p(
      class = "small-note",
      "Evidence currently comes from Wikipedia search results. ",
      "Retrieval does not guarantee completeness, authority or factual correctness."
    ),

    p(
      class = "small-note",
      "The hybrid model was evaluated on a binary SUPPORTS/REFUTES ",
      "complete-evidence FEVER subset. This automatic retrieval workflow ",
      "has not yet been independently benchmarked."
    ),

    p(
      class = "small-note",
      "The 80% review indicator is a prototype policy, not a validated ",
      "confidence guarantee. Human review is recommended for uncertain results."
    )
  )
)

server <- function(input, output, session) {

  result <- eventReactive(input$analyze, {

    claim <- trimws(input$claim)

    shiny::validate(
      shiny::need(nzchar(claim), "Please enter a claim.")
    )

    withProgress(
      message = "Searching and verifying claim...",
      value = 0,
      {
        incProgress(0.2, detail = "Retrieving evidence")

        answer <- verify_claim(claim)

        incProgress(0.8, detail = "Applying hybrid model")

        answer
      }
    )
  })

  observeEvent(input$clear, {
    updateTextAreaInput(session, "claim", value = "")
  })

  output$result <- renderUI({

    answer <- result()
    req(answer)

    if (identical(answer$status, "insufficient_evidence")) {

      return(
        tagList(
          h3("Verification result"),
          div(
            class = "alert alert-warning",
            h4("Insufficient evidence"),
            answer$message
          )
        )
      )
    }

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
          "Confidence is below the prototype's 80% review threshold."
        )
      } else {
        div(
          class = "alert alert-info",
          "Confidence is at or above the prototype's 80% review threshold. This does not guarantee correctness."
        )
      },

      h4("Automatically retrieved evidence"),

      h5(answer$source_title),

      div(
        class = "evidence-box",
        answer$evidence
      ),

      p(
        tags$a(
          href = answer$source_url,
          target = "_blank",
          "Open Wikipedia source"
        )
      ),

      h4("Model probabilities"),

      div(
        class = "metric",
        strong("TF-IDF - REFUTES: "),
        paste0(round(answer$tfidf_refutes * 100, 2), "%")
      ),

      div(
        class = "metric",
        strong("NLI - Contradiction: "),
        paste0(round(answer$contradiction_probability * 100, 2), "%")
      ),

      div(
        class = "metric",
        strong("NLI - Entailment: "),
        paste0(round(answer$entailment_probability * 100, 2), "%")
      ),

      div(
        class = "metric",
        strong("NLI - Neutral: "),
        paste0(round(answer$neutral_probability * 100, 2), "%")
      ),

      p(
        class = "small-note",
        paste("NLI prediction:", answer$nli_prediction)
      ),

      p(
        class = "small-note",
        "The selected passage is one retrieved candidate, not proof that all relevant evidence has been considered."
      )
    )
  })
}

shinyApp(ui = ui, server = server)