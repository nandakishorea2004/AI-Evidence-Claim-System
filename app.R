
# ============================================================
# TruthLens
# AI Hallucination Detection: Claim Verification Prototype
# ============================================================

suppressPackageStartupMessages({
  library(shiny)
  library(quanteda)
  library(Matrix)
  library(glmnet)
})

# ------------------------------------------------------------
# 1. Load the trained model and preprocessing metadata
# ------------------------------------------------------------

model_path <- "models/claim_only_class_weighted_s21.rds"
metadata_path <- "models/shiny_preprocessing_s21.rds"

if (!file.exists(model_path)) {
  stop("Model file not found: ", model_path)
}

if (!file.exists(metadata_path)) {
  stop("Preprocessing metadata not found: ", metadata_path)
}

model <- readRDS(model_path)
metadata <- readRDS(metadata_path)

vocabulary <- metadata$vocabulary
idf <- metadata$idf

expected_features <- model$glmnet.fit$dim[1]

if (length(vocabulary) != length(idf)) {
  stop("Vocabulary and IDF lengths do not match.")
}

if (length(vocabulary) != expected_features) {
  stop(
    "Feature mismatch: vocabulary has ",
    length(vocabulary),
    " features; model expects ",
    expected_features,
    "."
  )
}

class_names <- model$glmnet.fit$classnames

if (is.null(class_names) || length(class_names) != 2) {
  stop("Expected exactly two model classes.")
}

message("TruthLens model loaded successfully.")
message("Vocabulary size: ", length(vocabulary))
message("Classes: ", paste(class_names, collapse = ", "))

# ------------------------------------------------------------
# 2. Text preprocessing
# Must match Script 21
# ------------------------------------------------------------

normalize_rows <- function(matrix_data) {

  row_norms <- sqrt(
    Matrix::rowSums(matrix_data * matrix_data)
  )

  row_norms[row_norms == 0] <- 1

  Matrix::Diagonal(
    x = as.numeric(1 / row_norms)
  ) %*% matrix_data
}

prepare_claim_features <- function(claim_text) {

  tokenized <- quanteda::tokens(
    quanteda::corpus(claim_text),
    remove_punct = TRUE,
    remove_symbols = TRUE,
    remove_numbers = FALSE,
    split_hyphens = TRUE
  )

  claim_dfm <- quanteda::dfm(tokenized)

  # Match the training vocabulary and exact feature order.
  claim_dfm <- quanteda::dfm_match(
    claim_dfm,
    features = vocabulary
  )

  claim_counts <- methods::as(
    claim_dfm,
    "dgCMatrix"
  )

  # Apply training IDF values.
  claim_tfidf <- claim_counts %*%
    Matrix::Diagonal(x = idf)

  # Apply L2 normalization.
  normalize_rows(claim_tfidf)
}

# ------------------------------------------------------------
# 3. Prediction function
# ------------------------------------------------------------

predict_claim <- function(claim_text) {

  features <- prepare_claim_features(claim_text)

  if (ncol(features) != expected_features) {
    stop(
      "Input feature count does not match the trained model."
    )
  }

  prediction <- predict(
    model,
    newx = features,
    s = "lambda.min",
    type = "response"
  )

  # Handle multinomial and binomial model outputs.
  if (length(dim(prediction)) == 3) {

    probability_matrix <- matrix(
      prediction[, , 1],
      nrow = 1
    )

    colnames(probability_matrix) <- class_names

  } else {

    probability_matrix <- as.matrix(prediction)

    if (ncol(probability_matrix) == 1) {

      # For a binomial model, glmnet returns the
      # probability of the second class.
      second_class_probability <-
        as.numeric(probability_matrix[1, 1])

      probabilities <- c(
        1 - second_class_probability,
        second_class_probability
      )

      names(probabilities) <- class_names

      probability_matrix <- matrix(
        probabilities,
        nrow = 1
      )

      colnames(probability_matrix) <- class_names

    } else {

      colnames(probability_matrix) <- class_names
    }
  }

  if (
    nrow(probability_matrix) != 1 ||
    ncol(probability_matrix) != length(class_names)
  ) {
    stop("Unexpected prediction probability dimensions.")
  }

  probabilities <- as.numeric(probability_matrix[1, ])
  names(probabilities) <- class_names

  # Display the actual model prediction.
  predicted_class <- names(probabilities)[
    which.max(probabilities)
  ]

  list(
    claim = claim_text,
    predicted_class = predicted_class,
    probabilities = probabilities,
    feature_count = Matrix::nnzero(features)
  )
}

# ------------------------------------------------------------
# 4. User interface
# ------------------------------------------------------------

ui <- fluidPage(

  titlePanel(
    "AI Hallucination Detection: Claim Verification Prototype"
  ),

  tags$head(
    tags$style(HTML("
      body {
        background-color: #f5f7fb;
        color: #202938;
      }

      .main-container {
        max-width: 1050px;
      }

      .panel-card {
        background: #ffffff;
        padding: 24px;
        border-radius: 12px;
        margin-bottom: 20px;
        border: 1px solid #e1e6ef;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
      }

      .result-title {
        font-size: 28px;
        font-weight: 700;
        margin-top: 8px;
      }

      .support-label {
        color: #18794e;
      }

      .refute-label {
        color: #b42318;
      }

      .disclaimer {
        background: #fff7df;
        padding: 16px;
        border-radius: 8px;
        border-left: 4px solid #e6ad28;
      }

      .small-note {
        color: #64748b;
        font-size: 13px;
      }
    "))
  ),

  # ----------------------------------------------------------
  # Claim input
  # ----------------------------------------------------------

  div(
    class = "panel-card",

    h3("Check a claim"),

    p(
      "Enter a factual claim to receive a prediction ",
      "from the trained machine-learning model."
    ),

    textAreaInput(
      inputId = "claim",
      label = "Claim text",
      placeholder = "Example: The Earth orbits the Sun.",
      width = "100%",
      rows = 4
    ),

    actionButton(
      inputId = "analyze",
      label = "Analyze claim",
      class = "btn-primary"
    ),

    actionButton(
      inputId = "clear",
      label = "Clear"
    )
  ),

  # Prediction output
  uiOutput("result_ui"),

  # ----------------------------------------------------------
  # About and limitations
  # ----------------------------------------------------------

  div(
    class = "panel-card",

    h3("About AI Hallucination Detection"),

    p(
      "AI Hallucination Detection is a research prototype using a ",
      "class-weighted TF-IDF and logistic-regression ",
      "classifier trained on the FEVER fact-verification dataset."
    ),

    h4("How it works"),

    tags$ol(
      tags$li("The user enters a factual claim."),
      tags$li("The claim is converted into TF-IDF features."),
      tags$li("The trained classifier produces a prediction."),
      tags$li("The app displays the predicted class.")
    ),

    div(
      class = "disclaimer",

      strong("Important limitation"),

      p(
        "SUPPORTS and REFUTES are predicted labels, not ",
        "independent confirmation of factual truth. The app ",
        "does not retrieve external sources or independently ",
        "verify evidence. The model has not been specifically ",
        "validated on AI-generated hallucinations."
      )
    )
  )
)

# ------------------------------------------------------------
# 5. Shiny server
# ------------------------------------------------------------

server <- function(input, output, session) {

  # ----------------------------------------------------------
  # Claim prediction
  # ----------------------------------------------------------

  prediction_result <- eventReactive(
    input$analyze,
    {

      claim_text <- trimws(input$claim)

      validate(
        need(
          nzchar(claim_text),
          "Please enter a claim before analyzing."
        ),

        need(
          nchar(claim_text) <= 10000,
          "Please keep the claim under 10,000 characters."
        )
      )

      tryCatch(
        {
          predict_claim(claim_text)
        },
        error = function(e) {

          showNotification(
            paste(
              "Prediction failed:",
              conditionMessage(e)
            ),
            type = "error",
            duration = NULL
          )

          NULL
        }
      )
    },
    ignoreInit = TRUE
  )

  # ----------------------------------------------------------
  # Clear claim and prediction
  # ----------------------------------------------------------

  observeEvent(input$clear, {

    updateTextAreaInput(
      session,
      "claim",
      value = ""
    )

    prediction_result(NULL)
  })

  # ----------------------------------------------------------
  # Display prediction result
  # ----------------------------------------------------------

  output$result_ui <- renderUI({

    result <- prediction_result()

    if (is.null(result)) {
      return(NULL)
    }

    predicted_class <- result$predicted_class

    result_class <- if (
      identical(predicted_class, "SUPPORTS")
    ) {
      "support-label"
    } else {
      "refute-label"
    }

    div(
      class = "panel-card",

      h3("Prediction Result"),

      div(
        class = paste(
          "result-title",
          result_class
        ),

        predicted_class
      ),

      tags$hr(),

      h4("Claim analyzed"),

      p(result$claim),

      p(
        class = "small-note",
        "This is a machine-learning prediction, not independent factual verification."
      )
    )
  })
}

# ------------------------------------------------------------
# 6. Launch application
# ------------------------------------------------------------

shinyApp(
  ui = ui,
  server = server
)
