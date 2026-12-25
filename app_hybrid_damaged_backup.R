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
PYTHON_SCRIPT <- file.path(OUT, "47_tavily_retrieve_and_nli.py")

# FEVER-trained research models are retained separately and not used for live web verdicts.


required_files <- c(PYTHON, PYTHON_SCRIPT)

if (!all(file.exists(required_files))) {
  stop("A required Python, retrieval, or model file is missing.")
}

dir.create(TEMP, recursive = TRUE, showWarnings = FALSE)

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

  cat("Retrieving web evidence using Tavily...\n")
  retrieval <- retrieve_evidence(claim)

  candidates <- retrieval$candidates
  if (is.null(candidates)) candidates <- list()

  common <- list(
    candidates = candidates,
    source_count = retrieval$source_count,
    relevant_source_count = retrieval$relevant_source_count,
    supporting_source_count = retrieval$supporting_source_count,
    contradicting_source_count = retrieval$contradicting_source_count
  )

  if (identical(retrieval$status, "conflicting_evidence")) {
    return(c(list(
      status = "conflicting_evidence",
      prediction = "NOT_ENOUGH_INFO",
      message = retrieval$message
    ), common))
  }

  if (identical(retrieval$status, "insufficient_evidence")) {
    return(c(list(
      status = "insufficient_evidence",
      prediction = "NOT_ENOUGH_INFO",
      message = retrieval$message
    ), common))
  }

  verdict <- retrieval$verdict

  if (is.null(verdict) ||
      !verdict %in% c("SUPPORTS", "REFUTES")) {
    return(c(list(
      status = "insufficient_evidence",
      prediction = "NOT_ENOUGH_INFO",
      message = "Retrieved evidence was insufficient for a verdict."
    ), common))
  }

  evidence <- retrieval$selected_evidence

  if (is.null(evidence) || is.null(evidence$evidence)) {
    return(c(list(
      status = "insufficient_evidence",
      prediction = "NOT_ENOUGH_INFO",
      message = "No usable evidence passage was returned."
    ), common))
  }

  c(list(
    status = "evidence_found",
    prediction = verdict,
    evidence = evidence$evidence,
    source_title = evidence$title,
    source_url = evidence$url,
    nli_prediction = evidence$nli_prediction,
    contradiction_probability = as.numeric(evidence$contradiction_probability),
    entailment_probability = as.numeric(evidence$entailment_probability),
    neutral_probability = as.numeric(evidence$neutral_probability)
  ), common)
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
      "TruthLens uses Tavily web search to retrieve candidate evidence ",
      "and Natural Language Inference (NLI) to evaluate evidence against claims."
    ),

    p(
      "The system aggregates supporting and contradicting evidence to produce ",
      "SUPPORTS, REFUTES or NOT_ENOUGH_INFO verdicts."
    ),

    p(
      class = "small-note",
      "Evidence is retrieved from web search results. ",
      "Retrieval does not guarantee completeness, source authority or factual correctness."
    ),

    p(
      class = "small-note",
      "The separate FEVER-trained research models were evaluated ",
      "on a binary SUPPORTS/REFUTES complete-evidence subset. Their reported ",
      "metrics do not represent the accuracy of this live web retrieval workflow."
    ),

    p(
      class = "small-note",
      "This web retrieval workflow has not yet been independently benchmarked. ",
      "Human review is recommended before relying on important verdicts."
    )

    answer <- result()
    req(answer)

    candidates <- answer$candidates
    if (is.null(candidates)) candidates <- list()

    candidate_ui <- lapply(candidates, function(item) {

      title <- item$title
      if (is.null(title)) title <- "Untitled source"

      passage <- item$evidence
      if (is.null(passage)) passage <- "No passage available."

      prediction <- item$nli_prediction
      if (is.null(prediction)) prediction <- "Unavailable"

      link <- NULL
      if (!is.null(item$url) && nzchar(item$url)) {
        link <- tags$a(
          href = item$url,
          target = "_blank",
          "Open source"
        )
      }

      div(
        class = "evidence-box",
        h5(title),
        p(passage),
        p(strong("NLI prediction: "), prediction),
        p(link)
      )
    })

    count_value <- function(x) {
      if (is.null(x)) 0 else x
    }

    if (answer$status %in% c(
      "insufficient_evidence",
      "conflicting_evidence"
    )) {

      heading <- if (
        identical(answer$status, "conflicting_evidence")
      ) {
        "Conflicting evidence detected"
      } else {
        "Insufficient evidence"
      }

      message <- answer$message
      if (is.null(message)) {
        message <- "The retrieved sources did not establish a reliable verdict."
      }

      return(tagList(
        h3("NOT_ENOUGH_INFO"),
        div(
          class = "alert alert-warning",
          h4(heading),
          message
        ),
        div(
          class = "metric",
          strong("Retrieved sources: "),
          count_value(answer$source_count)
        ),
        div(
          class = "metric",
          strong("Supporting sources: "),
          count_value(answer$supporting_source_count)
        ),
        div(
          class = "metric",
          strong("Contradicting sources: "),
          count_value(answer$contradicting_source_count)
        ),
        h4("Retrieved web sources"),
        candidate_ui
      ))
    }

    prediction_color <- if (answer$prediction == "SUPPORTS") {
      "#16834a"
    } else {
      "#c0392b"
    }

    tagList(
      div(
        class = "result-title",
        style = paste0("color:", prediction_color),
        answer$prediction
      ),

      div(
        class = "alert alert-info",
        "Verdict generated using retrieved web evidence and NLI aggregation. It is not a calibrated confidence score or a validated web benchmark result."
      ),

      h4("Evidence summary"),

      div(
        class = "metric",
        strong("Retrieved sources: "),
        count_value(answer$source_count)
      ),

      div(
        class = "metric",
        strong("Relevant sources: "),
        count_value(answer$relevant_source_count)
      ),

      div(
        class = "metric",
        strong("Supporting sources: "),
        count_value(answer$supporting_source_count)
      ),

      div(
        class = "metric",
        strong("Contradicting sources: "),
        count_value(answer$contradicting_source_count)
      ),

      h4("Selected evidence"),
      h5(answer$source_title),
      div(
        class = "evidence-box",
        answer$evidence
      ),
      p(
        tags$a(
          href = answer$source_url,
          target = "_blank",
          "Open web source"
        )
      ),

      h4("Retrieved source analysis"),
      candidate_ui,

      h4("Selected passage NLI probabilities"),

      div(
        class = "metric",
        strong("Contradiction: "),
        paste0(round(answer$contradiction_probability * 100, 2), "%")
      ),

      div(
        class = "metric",
        strong("Entailment: "),
        paste0(round(answer$entailment_probability * 100, 2), "%")
      ),

      div(
        class = "metric",
        strong("Neutral: "),
        paste0(round(answer$neutral_probability * 100, 2), "%")
      ),

      p(
        class = "small-note",
        paste("Selected passage NLI prediction:", answer$nli_prediction)
      ),

      p(
        class = "small-note",
        "Automated retrieval can miss relevant information. Review the original sources before treating the verdict as established fact."
      )
    )
  })
}

shinyApp(ui = ui, server = server)
