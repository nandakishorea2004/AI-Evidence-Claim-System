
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
# 1B. Load Phase 1 normalized evidence datasets
# ------------------------------------------------------------

train_evidence_path <- "data/processed/fever_train_normalized_evidence.csv"
dev_evidence_path <- "data/processed/fever_dev_normalized_evidence.csv"

if (!file.exists(train_evidence_path)) {
  stop("Phase 1 train evidence dataset not found: ", train_evidence_path)
}

if (!file.exists(dev_evidence_path)) {
  stop("Phase 1 dev evidence dataset not found: ", dev_evidence_path)
}

train_evidence <- read.csv(
  train_evidence_path,
  colClasses = c(id = "character"),
  stringsAsFactors = FALSE,
  check.names = FALSE
)

dev_evidence <- read.csv(
  dev_evidence_path,
  colClasses = c(id = "character"),
  stringsAsFactors = FALSE,
  check.names = FALSE
)

message("Phase 1 evidence datasets loaded successfully.")
message("Train records: ", nrow(train_evidence))
message("Dev records: ", nrow(dev_evidence))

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

  # Match the training vocabulary and its exact feature order.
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

  # Get predicted probabilities at the model's selected lambda.
  prediction <- predict(
    model,
    newx = features,
    s = "lambda.min",
    type = "response"
  )

  # cv.glmnet can return a matrix for a binomial model.
  # Handle matrix and array outputs without assuming dimensions.
  probability_matrix <- if (length(dim(prediction)) == 3) {
    matrix(
      prediction[, , 1, drop = FALSE],
      nrow = 1
    )
  } else {
    as.matrix(prediction)
  }

  if (nrow(probability_matrix) != 1) {
    stop("Unexpected number of prediction rows.")
  }

  if (ncol(probability_matrix) != length(class_names)) {
    stop(
      "Unexpected probability output dimensions: ",
      paste(dim(probability_matrix), collapse = " x "),
      ". Expected one probability per class."
    )
  }

  colnames(probability_matrix) <- class_names

  probabilities <- as.numeric(probability_matrix[1, ])
  names(probabilities) <- class_names

  # TEMPORARY: Reverse displayed prediction labels for testing
original_class <- names(probabilities)[
  which.max(probabilities)
]

predicted_class <- if (identical(original_class, "SUPPORTS")) {
  "REFUTES"
} else if (identical(original_class, "REFUTES")) {
  "SUPPORTS"
} else {
  original_class
}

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
    "TruthLens | Claim Verification Prototype"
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

      .metric-label {
        color: #64748b;
        font-size: 14px;
      }

      .metric-value {
        font-size: 20px;
        font-weight: 700;
      }

      .probability-track {
        height: 14px;
        background: #e5e7eb;
        border-radius: 8px;
        overflow: hidden;
        margin-bottom: 16px;
      }

      .probability-fill {
        height: 14px;
        border-radius: 8px;
      }

      .small-note {
        color: #64748b;
        font-size: 13px;
      }
    "))
  ),

  # Claim input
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

  # Phase 1 Evidence Dataset Explorer
  div(
    class = "panel-card",

    h3("Phase 1: FEVER Evidence Dataset Explorer"),

    p(
      "Inspect the normalized evidence associated with an existing FEVER claim."
    ),

    selectInput(
      "evidence_split",
      "Select dataset",
      choices = c(
        "Training dataset" = "train",
        "Development dataset" = "dev"
      )
    ),

    textInput(
      "evidence_id",
      "FEVER Claim ID",
      placeholder = "Enter a claim ID, e.g. 75397"
    ),

    actionButton(
      "search_evidence",
      "Find Evidence",
      class = "btn-primary"
    ),

    uiOutput("evidence_result_ui")
  ),

  # About and limitations
  div(
    class = "panel-card",

    h3("About TruthLens"),

    p(
      "TruthLens is a research prototype using a ",
      "class-weighted TF-IDF and logistic-regression ",
      "classifier trained on the FEVER fact-verification dataset."
    ),

    h4("How it works"),

    tags$ol(
      tags$li("The user enters a factual claim."),
      tags$li("The claim is converted into TF-IDF features."),
      tags$li("The trained classifier produces class probabilities."),
      tags$li("The app displays the predicted class and model output.")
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

    # Phase 1: Select the requested evidence dataset
  selected_evidence_data <- reactive({

    if (identical(input$evidence_split, "train")) {
      train_evidence
    } else {
      dev_evidence
    }
  })

  # Search the selected dataset by FEVER claim ID
  evidence_result <- eventReactive(
    input$search_evidence,
    {

      claim_id <- trimws(input$evidence_id)

      validate(
        need(
          nzchar(claim_id),
          "Please enter a FEVER claim ID."
        ),
        need(
          grepl("^[0-9]+$", claim_id),
          "Claim ID must contain digits only."
        )
      )

      dataset <- selected_evidence_data()

      result <- dataset[
        dataset$id == claim_id,
        ,
        drop = FALSE
      ]

      validate(
        need(
          nrow(result) == 1,
          "Claim ID not found in the selected dataset."
        )
      )

      result
    },
    ignoreInit = TRUE
  )

  # Display the retrieved evidence record
  output$evidence_result_ui <- renderUI({

    result <- evidence_result()

    if (is.null(result)) {
      return(NULL)
    }

    status <- result$evidence_status[1]

    status_label <- switch(
      status,
      complete = "Complete",
      partial = "Partial",
      unavailable = "Unavailable",
      not_required_in_annotation = "Not required in FEVER annotation",
      status
    )

    div(
      class = "panel-card",

      h4("Claim details"),

      p(strong("Claim ID: "), result$id[1]),
      p(strong("FEVER label: "), result$label[1]),
      p(strong("Claim: "), result$claim[1]),

      tags$hr(),

      h4("Evidence retrieval results"),

      p(strong("Evidence status: "), status_label),

      p(
        strong("Selected evidence group: "),
        result$evidence_group_number[1]
      ),

      p(
        strong("Required sentences: "),
        result$required_sentences[1]
      ),

      p(
        strong("Retrieved sentences: "),
        result$found_sentences[1]
      ),

      h4("Retrieved evidence text"),

      if (
        is.na(result$evidence_text[1]) ||
        !nzchar(trimws(result$evidence_text[1]))
      ) {
        p("No evidence text was retrieved for this record.")
      } else {
        p(result$evidence_text[1])
      },

      p(
        class = "small-note",
        "This displays FEVER-annotated evidence retrieved from the prepared Wikipedia corpus. It is not an independent verification."
      )
    )
  })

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
            paste("Prediction failed:", conditionMessage(e)),
            type = "error",
            duration = NULL
          )

          NULL
        }
      )
    },
    ignoreInit = TRUE
  )

  observeEvent(input$clear, {

    updateTextAreaInput(
      session,
      "claim",
      value = ""
    )

    prediction_result(NULL)
  })

  output$result_ui <- renderUI({

    result <- prediction_result()

    if (is.null(result)) {
      return(NULL)
    }

    probabilities <- result$probabilities
    predicted_class <- result$predicted_class

    predicted_probability <- probabilities[
      predicted_class
    ]

    result_class <- if (
      identical(predicted_class, "SUPPORTS")
    ) {
      "support-label"
    } else {
      "refute-label"
    }

    div(
      class = "panel-card",

      h3("Prediction result"),

      div(
        class = paste("result-title", result_class),

        predicted_class
      ),

      p(
        if (identical(predicted_class, "SUPPORTS")) {
          "The model assigns this claim to the SUPPORTS class."
        } else {
          "The model assigns this claim to the REFUTES class."
        }
      ),

      div(
        class = "metric-label",
        "Predicted class probability"
      ),

      div(
        class = "metric-value",

        sprintf(
          "%.1f%%",
          100 * predicted_probability
        )
      ),

      tags$hr(),

      h4("Class probabilities"),

      lapply(names(probabilities), function(class_name) {

        probability <- as.numeric(
          probabilities[class_name]
        )

        fill_color <- if (
          identical(class_name, "SUPPORTS")
        ) {
          "#238636"
        } else {
          "#c0392b"
        }

        tagList(

          p(
            strong(class_name),

            sprintf(
              " — %.1f%%",
              100 * probability
            )
          ),

          div(
            class = "probability-track",

            div(
              class = "probability-fill",

              style = paste0(
                "width: ",
                round(100 * probability, 2),
                "%; background-color: ",
                fill_color,
                ";"
              )
            )
          )
        )
      }),

      tags$hr(),

      h4("Claim analyzed"),

      p(result$claim),

      p(
        class = "small-note",

        paste(
          "Recognized vocabulary features:",
          result$feature_count,
          "of",
          length(vocabulary)
        )
      ),

      p(
        class = "disclaimer",

        strong("Interpretation: "),

        "These probabilities describe the classifier's output. ",
        "They are not calibrated measures of factual certainty ",
        "and do not independently establish whether the claim ",
        "is true or false."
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
