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

TFIDF_PATH <- file.path(OUT, "37B_hybrid_claim_only_model.rds")
HYBRID_PATH <- file.path(OUT, "41_hybrid_model_with_threshold.rds")

required_files <- c(
  PYTHON, PYTHON_SCRIPT, TFIDF_PATH, HYBRID_PATH
)

if (!all(file.exists(required_files))) {
  stop("A required Python, retrieval, or model file is missing.")
}

dir.create(TEMP, recursive = TRUE, showWarnings = FALSE)

cat("Loading models...\n")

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

  evidence <- retrieval$selected_evidence

  probability_data <- list(
    contradiction_probability = if (!is.null(evidence$contradiction_probability)) as.numeric(evidence$contradiction_probability) else NA_real_,
    entailment_probability = if (!is.null(evidence$entailment_probability)) as.numeric(evidence$entailment_probability) else NA_real_,
    neutral_probability = if (!is.null(evidence$neutral_probability)) as.numeric(evidence$neutral_probability) else NA_real_,
    nli_prediction = if (!is.null(evidence$nli_prediction)) evidence$nli_prediction else "Unavailable"
  )

  if (identical(retrieval$status, "conflicting_evidence")) {
    return(c(list(
      status = "conflicting_evidence",
      prediction = "NOT_ENOUGH_INFO",
      message = retrieval$message
    ), probability_data, common))
  }

  if (identical(retrieval$status, "insufficient_evidence")) {
    return(c(list(
      status = "insufficient_evidence",
      prediction = "NOT_ENOUGH_INFO",
      message = retrieval$message
    ), probability_data, common))
  }

  verdict <- retrieval$verdict

  if (is.null(verdict) ||
      !verdict %in% c("SUPPORTS", "REFUTES")) {
    return(c(list(
      status = "insufficient_evidence",
      prediction = "NOT_ENOUGH_INFO",
      message = "Retrieved evidence was insufficient for a verdict."
    ), probability_data, common))
  }

  evidence <- retrieval$selected_evidence

  if (is.null(evidence) || is.null(evidence$evidence)) {
    return(c(list(
      status = "insufficient_evidence",
      prediction = "NOT_ENOUGH_INFO",
      message = "No usable evidence passage was returned."
    ), probability_data, common))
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

  tags$head(
    tags$title("An Evidence-Based Approach to Verification of AI-GeneratedClaims."),
    tags$meta(
      name = "viewport",
      content = "width=device-width, initial-scale=1"
    ),
    tags$style(HTML("
      :root {
        --forest: #003b25;
        --forest-dark: #002d1c;
        --green: #08783d;
        --green-bright: #36c968;
        --mint: #effaf3;
        --ink: #17251d;
        --muted: #52677b;
        --border: #c7e3d2;
      }

      html, body {
        min-height: 100%;
        margin: 0;
        background: var(--mint);
        color: var(--ink);
        font-family: Inter, 'Segoe UI', Arial, sans-serif;
        font-size: 16px;
      }

      /* Full-width Loki masthead */
      .loki-topbar {
        width: 100%;
        min-height: 94px;
        padding: 0 4%;
        display: flex;
        align-items: center;
        gap: 30px;
        box-sizing: border-box;
        color: #fff;
        background: linear-gradient(105deg, #00331f, #00452a 55%, #00331f);
        border-bottom: 5px solid #1ca94e;
      }

      .loki-brand {
        color: #fff;
        font-size: clamp(23px, 2.45vw, 40px);
        line-height: 1.15;
        font-weight: 650;
        letter-spacing: -.8px;
        white-space: nowrap;
      }

      .loki-brand span {
        color: var(--green-bright);
        font-weight: 800;
      }

      .topbar-divider {
        width: 2px;
        height: 48px;
        background: rgba(255,255,255,.88);
      }

      .topbar-subtitle {
        color: rgba(255,255,255,.95);
        font-size: clamp(15px, 1.55vw, 25px);
        white-space: nowrap;
      }

      .topbar-spacer { flex: 1; }

      .topbar-icon {
        width: 53px;
        height: 53px;
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1.5px solid rgba(255,255,255,.9);
        border-radius: 50%;
        color: #fff;
        font-size: 24px;
      }

      .container-fluid {
        width: 100%;
        max-width: 1700px;
        padding-left: 3.6%;
        padding-right: 3.6%;
      }

      .page-wrap {
        padding-top: 21px;
        padding-bottom: 35px;
      }

      .main-panel {
        background: #fff;
        border: 1.5px solid var(--border);
        border-radius: 23px;
        padding: 35px 3.7% 31px;
        margin-top: 0;
        margin-bottom: 20px;
        box-shadow: 0 5px 18px rgba(12, 73, 39, .055);
      }

      .intro-block {
        border-left: 6px solid #08783d;
        border-radius: 3px;
        padding-left: 25px;
        margin: 0 0 24px;
      }

      .section-heading {
        margin: 0 0 7px;
        color: #123d29;
        font-size: clamp(25px, 2.5vw, 40px);
        font-weight: 750;
        line-height: 1.2;
        letter-spacing: -.8px;
      }

      .section-description {
        color: var(--muted);
        margin: 0;
        font-size: clamp(15px, 1.45vw, 23px);
        line-height: 1.45;
      }

      .control-label {
        color: #123d29;
        font-size: clamp(16px, 1.45vw, 23px);
        font-weight: 700;
        margin: 0 0 10px;
      }

      .form-group { margin-bottom: 0; }

      textarea.form-control {
        width: 100%;
        min-height: 86px;
        padding: 14px 17px;
        border: 1.5px solid #cbd6e0;
        border-radius: 12px;
        box-shadow: none;
        color: #17251d;
        font-size: clamp(15px, 1.35vw, 21px);
        line-height: 1.5;
        resize: vertical;
      }

      textarea.form-control:focus {
        border-color: #16864a;
        box-shadow: 0 0 0 3px rgba(22, 134, 74, .10);
      }

      .action-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 12px;
        margin-top: 15px;
      }

      .btn {
        min-height: 53px;
        padding: 12px 25px;
        border-radius: 12px;
        font-size: clamp(15px, 1.25vw, 20px);
        font-weight: 650;
        box-shadow: none;
      }

      .btn-primary {
        color: #fff;
        background: linear-gradient(110deg, #087a3e, #004a2b);
        border: 1px solid #087a3e;
      }

      .btn-primary:hover, .btn-primary:focus {
        color: #fff;
        background: #003d27;
        border-color: #003d27;
      }

      .btn-default {
        color: #075b32;
        background: #fff;
        border: 1.5px solid #08783d;
      }

      .btn-default:hover, .btn-default:focus {
        color: #003d27;
        background: #f0faf3;
        border-color: #075b32;
      }

      hr {
        border: 0;
        border-top: 1px solid #edf1ee;
        margin: 25px 0 18px;
      }

      /* Existing server output classes are intentionally retained */
      .result-title {
        margin: 0 0 15px;
        font-size: clamp(24px, 2vw, 34px);
        font-weight: 800;
        letter-spacing: -.5px;
      }

      .alert {
        padding: 15px 18px;
        border-radius: 12px;
        margin: 0 0 20px;
        font-size: clamp(14px, 1.15vw, 18px);
        line-height: 1.5;
      }

      .alert-info {
        color: #52645a;
        background: #edf8f0;
        border: 1.5px solid #b9dfc5;
      }

      .alert-warning {
        color: #74551f;
        background: #fbf7ed;
        border: 1px solid #eee2c5;
      }

      h4 {
        margin: 22px 0 10px;
        color: #152b20;
        font-size: clamp(18px, 1.55vw, 25px);
        font-weight: 750;
      }

      .metric {
        min-height: 39px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 15px;
        padding: 7px 18px;
        margin-bottom: 4px;
        background: #eef1f2;
        border-radius: 10px;
        color: #17221c;
        font-size: clamp(14px, 1.25vw, 20px);
      }

      .metric strong { font-weight: 650; }
      .metric strong + * { color: #075b32; }

      .evidence-box {
        background: #f7faf8;
        border: 1px solid #dce9e0;
        border-left: 4px solid #08783d;
        border-radius: 10px;
        padding: 16px 18px;
        margin: 10px 0 13px;
        white-space: pre-wrap;
        line-height: 1.65;
        overflow-wrap: anywhere;
      }

      .evidence-box h5 {
        margin-top: 0;
        color: #123d29;
        font-weight: 700;
        font-size: 16px;
      }

      a {
        color: #08783d;
        font-weight: 650;
        text-decoration: none;
      }

      a:hover {
        color: #003d27;
        text-decoration: underline;
      }

      .small-note {
        color: #748078;
        font-size: 12px;
        line-height: 1.55;
        margin-top: 12px;
      }

      @media (max-width: 760px) {
        .loki-topbar {
          min-height: 75px;
          padding: 0 16px;
          gap: 12px;
        }
        .loki-brand {
          white-space: normal;
          font-size: 21px;
        }
        .topbar-divider {
          height: 34px;
        }
        .topbar-subtitle {
          white-space: normal;
          font-size: 13px;
        }
        .topbar-icon {
          width: 40px;
          height: 40px;
          font-size: 19px;
        }
        .container-fluid {
          padding-left: 13px;
          padding-right: 13px;
        }
        .page-wrap { padding-top: 13px; }
        .main-panel {
          padding: 23px 17px;
          border-radius: 16px;
        }
        .intro-block { padding-left: 15px; }
        .btn {
          min-height: 47px;
          padding: 10px 15px;
        }
      }
    "))
  ),

  div(
    class = "loki-topbar",
    div(
      class = "loki-brand",
      span(""),
      "An Evidence-Based Approach to Verification of AI-Generated Claims."
    ),
    
  ),

  div(
    class = "container-fluid page-wrap",

    div(
      class = "main-panel",

      div(
        class = "intro-block",
        h2(class = "section-heading", "Verify a factual claim"),
        p(
          class = "section-description",
          "Enter a claim. It will automatically search for evidence."
        )
      ),

      textAreaInput(
        "claim",
        tagList(icon("file-text-o"), "  Your claim"),
        rows = 3,
        placeholder = "Enter Your claim here...",
        width = "100%"
      ),

      div(
        class = "action-row",
        actionButton(
          "analyze",
          label = tagList(icon("search"), "  Retrieve evidence and verify"),
          class = "btn-primary"
        ),
        actionButton(
          "clear",
          label = tagList(icon("refresh"), "  Clear"),
          class = "btn-default"
        )
      ),

      tags$hr(),

      uiOutput("result")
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

        incProgress(0.8, detail = "Aggregating evidence")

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

    probability_value <- function(x) {
      if (is.null(x) || length(x) == 0 || is.na(x[1])) {
        "Unavailable"
      } else {
        paste0(round(as.numeric(x[1]) * 100, 2), "%")
      }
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
        h3("Not Enough Information"),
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
        h4("NLI probabilities"),
        div(class = "metric", strong("Contradiction: "), probability_value(answer$contradiction_probability)),
        div(class = "metric", strong("Entailment: "), probability_value(answer$entailment_probability)),
        div(class = "metric", strong("Neutral: "), probability_value(answer$neutral_probability)),
        p(class = "small-note", strong("NLI prediction: "), if (is.null(answer$nli_prediction) || length(answer$nli_prediction) == 0) "Unavailable" else answer$nli_prediction),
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



