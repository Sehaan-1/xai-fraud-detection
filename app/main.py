# app/main.py
"""
Real-Time Explainable AI (XAI) Engine — FastAPI Backend
========================================================
Provides a /predict endpoint that returns:
  - Fraud probability score
  - Binary prediction (Fraud / Not Fraud)
  - SHAP values explaining the prediction

Author  : MLOps Capstone
Version : 1.0.0
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import shap
import uvicorn
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field, field_validator, model_validator
from pythonjsonlogger import jsonlogger

# ──────────────────────────────────────────────────────────────────
# LOGGING CONFIGURATION
# ──────────────────────────────────────────────────────────────────
def _configure_logging() -> logging.Logger:
    """Configure structured JSON logging for production observability."""
    logger = logging.getLogger("xai_fraud_engine")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler   = logging.StreamHandler()
        formatter = jsonlogger.JsonFormatter(
            fmt="%(asctime)s %(name)s %(levelname)s %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger

logger = _configure_logging()

# ──────────────────────────────────────────────────────────────────
# ARTIFACT PATHS
# ──────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent
MODELS_DIR    = BASE_DIR / "models"
STATIC_DIR    = BASE_DIR / "static"

# Record the exact moment the process started
_SERVER_START_TIME: float = time.time()

MODEL_PATH     = MODELS_DIR / "xgboost_fraud_model.joblib"
EXPLAINER_PATH = MODELS_DIR / "shap_explainer.joblib"
ENCODERS_PATH  = MODELS_DIR / "label_encoders.joblib"
FEATURES_PATH  = MODELS_DIR / "feature_columns.joblib"
THRESHOLD_PATH = MODELS_DIR / "optimal_threshold.joblib"
METADATA_PATH  = MODELS_DIR / "model_metadata.json"


# ──────────────────────────────────────────────────────────────────
# GLOBAL MODEL REGISTRY
# Loaded once at startup; shared across all requests (thread-safe for reads)
# ──────────────────────────────────────────────────────────────────
class ModelRegistry:
    """Singleton container for all ML artifacts."""

    model          : Any = None
    explainer      : Any = None
    label_encoders : Dict[str, Any] = {}
    feature_columns: List[str] = []
    threshold      : float = 0.5
    metadata       : Dict[str, Any] = {}
    is_ready       : bool = False


registry = ModelRegistry()


def _load_artifacts() -> None:
    """
    Load all ML artifacts from disk into the ModelRegistry.
    Called once during application startup via the lifespan handler.

    Raises:
        FileNotFoundError : If any critical artifact file is missing.
        RuntimeError      : If artifact loading fails for any reason.
    """
    logger.info("Loading ML artifacts...", extra={"artifact_dir": str(MODELS_DIR)})

    required_files = {
        "XGBoost model"  : MODEL_PATH,
        "SHAP explainer" : EXPLAINER_PATH,
        "Label encoders" : ENCODERS_PATH,
        "Feature columns": FEATURES_PATH,
        "Threshold"      : THRESHOLD_PATH,
    }

    # Validate all required files exist before loading any
    for name, path in required_files.items():
        if not path.exists():
            raise FileNotFoundError(
                f"❌ Missing artifact '{name}' at: {path}\n"
                f"   Run the Colab notebook and place artifacts in: {MODELS_DIR}"
            )

    try:
        registry.model           = joblib.load(MODEL_PATH)
        registry.explainer       = joblib.load(EXPLAINER_PATH)
        registry.label_encoders  = joblib.load(ENCODERS_PATH)
        registry.feature_columns = joblib.load(FEATURES_PATH)
        registry.threshold       = float(joblib.load(THRESHOLD_PATH))

        if METADATA_PATH.exists():
            with open(METADATA_PATH) as f:
                registry.metadata = json.load(f)

        registry.is_ready = True

        logger.info(
            "All ML artifacts loaded successfully.",
            extra={
                "n_features"       : len(registry.feature_columns),
                "threshold"        : registry.threshold,
                "model_type"       : type(registry.model).__name__,
                "model_best_iter"  : registry.metadata.get("best_xgb_iteration"),
            }
        )

    except Exception as exc:
        registry.is_ready = False
        logger.error("Failed to load artifacts.", extra={"error": str(exc)})
        raise RuntimeError(f"Artifact loading failed: {exc}") from exc


# ──────────────────────────────────────────────────────────────────
# LIFESPAN HANDLER (replaces deprecated @app.on_event)
# ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Loads artifacts on startup; logs shutdown on teardown.
    """
    # --- STARTUP ---
    logger.info("🚀 XAI Fraud Detection Engine starting up...")
    _load_artifacts()
    logger.info("✅ Application ready to serve requests.")
    yield
    # --- SHUTDOWN ---
    logger.info("🛑 XAI Fraud Detection Engine shutting down.")


# ──────────────────────────────────────────────────────────────────
# FASTAPI APPLICATION
# ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Real-Time XAI Fraud Detection Engine",
    description = (
        "Production-grade credit card fraud detection API with real-time SHAP "
        "explainability. Each prediction is accompanied by feature-level SHAP values "
        "that explain *why* the model made its decision."
    ),
    version     = "1.0.0",
    contact     = {
        "name" : "MLOps Capstone",
        "email": "mlops@example.com",
    },
    license_info={
        "name": "MIT",
    },
    lifespan    = lifespan,
    docs_url    = None,
    redoc_url   = None,
)

# CORS — allow all origins in dev; restrict to specific domains in prod
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# Prometheus metrics endpoint at /metrics
Instrumentator().instrument(app).expose(app)

# Browser UI assets for the fraud analyst console
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ──────────────────────────────────────────────────────────────────
# PYDANTIC SCHEMAS
# ──────────────────────────────────────────────────────────────────
class TransactionData(BaseModel):
    """
    Input schema for a single credit card transaction.

    All features mirror those engineered in the Colab training notebook.
    Categorical fields must match the label encoder's known classes;
    unknown categories fall back to 0 (encoded as the first class seen during training).
    """

    # --- Core Transaction Features ---
    transactionAmount: float = Field(
        ...,
        ge=0.0,
        description="Transaction amount in USD. Must be non-negative.",
        example=149.99
    )
    transactionType: str = Field(
        ...,
        description="Type of transaction (e.g., PURCHASE, REVERSAL, ADDRESS_VERIFICATION).",
        example="PURCHASE"
    )

    # --- Point-of-Sale Features ---
    posEntryMode: str = Field(
        ...,
        description="How the card data was entered at the POS terminal.",
        example="05"
    )
    posConditionCode: str = Field(
        ...,
        description="Condition of the POS terminal at time of transaction.",
        example="00"
    )

    # --- Geographic Features ---
    merchantCountryCode: str = Field(
        ...,
        description="ISO country code of the merchant.",
        example="US"
    )
    acqCountry: str = Field(
        ...,
        description="ISO country code of the acquiring bank.",
        example="US"
    )

    # --- Time-Based Engineered Features ---
    transactionHour: int = Field(
        ...,
        ge=0,
        le=23,
        description="Hour of the transaction (0–23, 24h format).",
        example=14
    )
    transactionDayOfWeek: int = Field(
        ...,
        ge=0,
        le=6,
        description="Day of the week (0=Monday, 6=Sunday).",
        example=2
    )
    transactionMonth: int = Field(
        ...,
        ge=1,
        le=12,
        description="Calendar month of the transaction (1–12).",
        example=6
    )
    transactionYear: int = Field(
        ...,
        ge=2000,
        le=2100,
        description="Calendar year of the transaction.",
        example=2024
    )
    isWeekend: int = Field(
        ...,
        ge=0,
        le=1,
        description="1 if the transaction occurred on Saturday or Sunday, else 0.",
        example=0
    )
    isLateNight: int = Field(
        ...,
        ge=0,
        le=1,
        description="1 if the transaction occurred between 11 PM and 5 AM, else 0.",
        example=0
    )

    # --- Security Engineered Features ---
    cvvMatch: int = Field(
        ...,
        ge=0,
        le=1,
        description="1 if the entered CVV matches the card CVV, 0 if mismatch.",
        example=1
    )

    # --- Account History Features ---
    accountAgeDays: float = Field(
        ...,
        ge=0.0,
        description="Number of days since the account was opened.",
        example=730.0
    )
    daysSinceAddressChange: float = Field(
        ...,
        ge=0.0,
        description="Number of days since the last billing address change.",
        example=365.0
    )

    # --- Card Validity Features ---
    daysUntilExpiry: float = Field(
        ...,
        description="Days until the card expires (negative = already expired).",
        example=540.0
    )
    isCardExpired: int = Field(
        ...,
        ge=0,
        le=1,
        description="1 if the card was expired at the time of the transaction, else 0.",
        example=0
    )

    # --- Derived Amount Feature ---
    logTransactionAmount: float = Field(
        ...,
        description="Natural log of (transactionAmount + 1). Pre-compute on client side.",
        example=5.012
    )

    @field_validator("transactionAmount")
    @classmethod
    def validate_amount(cls, v: float) -> float:
        """Reject unrealistically large transaction amounts."""
        if v > 1_000_000:
            raise ValueError("transactionAmount exceeds maximum allowed value of $1,000,000.")
        return round(v, 2)

    @model_validator(mode="after")
    def validate_log_amount_consistency(self) -> "TransactionData":
        """Ensure logTransactionAmount is consistent with transactionAmount."""
        expected_log = float(np.log1p(self.transactionAmount))
        tolerance    = 0.01
        if abs(self.logTransactionAmount - expected_log) > tolerance:
            # Auto-correct instead of rejecting — be lenient with clients
            self.logTransactionAmount = round(expected_log, 6)
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "transactionAmount"    : 149.99,
                "transactionType"      : "PURCHASE",
                "posEntryMode"         : "05",
                "posConditionCode"     : "00",
                "merchantCountryCode"  : "US",
                "acqCountry"           : "US",
                "transactionHour"      : 14,
                "transactionDayOfWeek" : 2,
                "transactionMonth"     : 6,
                "transactionYear"      : 2024,
                "isWeekend"            : 0,
                "isLateNight"          : 0,
                "cvvMatch"             : 1,
                "accountAgeDays"       : 730.0,
                "daysSinceAddressChange": 365.0,
                "daysUntilExpiry"      : 540.0,
                "isCardExpired"        : 0,
                "logTransactionAmount" : 5.0116,
            }
        }
    }


class PredictionResponse(BaseModel):
    """
    Response schema for the /predict endpoint.

    Combines the binary prediction, probability score, and SHAP explanation
    into a single, self-contained response.
    """
    prediction_label    : str   = Field(..., description="'Fraud' or 'Not Fraud'")
    prediction_binary   : int   = Field(..., description="1=Fraud, 0=Not Fraud")
    fraud_probability   : float = Field(..., description="Probability of fraud (0.0–1.0)")
    threshold_used      : float = Field(..., description="Classification threshold applied")
    shap_values         : Dict[str, float] = Field(
        ...,
        description=(
            "SHAP values for each feature. Positive = pushes toward Fraud, "
            "Negative = pushes toward Not Fraud. Units are in log-odds."
        )
    )
    shap_base_value     : float = Field(
        ...,
        description="SHAP base value (expected model output over background dataset)"
    )
    top_fraud_drivers   : List[Dict[str, Any]] = Field(
        ...,
        description="Top 5 features driving the fraud prediction, sorted by |SHAP| descending."
    )
    model_version       : str   = Field(..., description="Model version identifier")
    processing_time_ms  : float = Field(..., description="Server-side inference time in ms")

    model_config = {"arbitrary_types_allowed": True}


class HealthResponse(BaseModel):
    """Response schema for health check endpoints."""
    status      : str
    model_ready : bool
    version     : str
    model_metadata: Optional[Dict[str, Any]] = None


class ErrorResponse(BaseModel):
    """Standardized error response schema."""
    error  : str
    detail : str
    code   : int


# ──────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────────
def _preprocess_input(transaction: TransactionData) -> pd.DataFrame:
    """
    Convert a TransactionData Pydantic model into a preprocessed DataFrame
    that matches the exact feature matrix used during model training.

    Args:
        transaction: Validated incoming transaction payload.

    Returns:
        Single-row DataFrame with features in training order.

    Raises:
        ValueError: If a required feature column is missing after preprocessing.
    """
    # Step 1: Convert Pydantic model to flat dictionary
    raw_dict = transaction.model_dump()

    # Step 2: Label-encode categorical string features
    categorical_features = list(registry.label_encoders.keys())
    for col in categorical_features:
        if col in raw_dict:
            le = registry.label_encoders[col]
            val = str(raw_dict[col])
            if val in le.classes_:
                raw_dict[col] = int(le.transform([val])[0])
            else:
                # Unknown category — use 0 as a safe fallback
                logger.warning(
                    f"Unknown category '{val}' for feature '{col}'. Defaulting to 0.",
                    extra={"feature": col, "value": val}
                )
                raw_dict[col] = 0

    # Step 3: Build DataFrame with features in exact training order
    df = pd.DataFrame([raw_dict])

    # Step 4: Select and reorder columns to match training feature matrix
    missing_cols = set(registry.feature_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Preprocessed input is missing required features: {missing_cols}"
        )

    df = df[registry.feature_columns]

    return df


def _compute_shap_explanation(
    df_input: pd.DataFrame
) -> tuple[np.ndarray, float]:
    """
    Compute SHAP values for a single preprocessed input row.

    Args:
        df_input: Single-row preprocessed feature DataFrame.

    Returns:
        Tuple of (shap_values_array, base_value).
    """
    shap_result = registry.explainer(df_input)
    shap_vals   = shap_result.values[0]   # Shape: (n_features,)
    base_val    = float(shap_result.base_values[0])
    return shap_vals, base_val


def _build_top_drivers(
    shap_vals   : np.ndarray,
    feature_names: List[str],
    feature_values: Dict[str, Any],
    top_n       : int = 5
) -> List[Dict[str, Any]]:
    """
    Extract the top-N features by absolute SHAP value magnitude.

    Args:
        shap_vals     : SHAP value array (one per feature).
        feature_names : Ordered list of feature names.
        feature_values: Actual feature values from the input.
        top_n         : Number of top drivers to return.

    Returns:
        List of dicts with keys: feature, shap_value, feature_value, direction.
    """
    shap_abs    = np.abs(shap_vals)
    top_indices = np.argsort(shap_abs)[::-1][:top_n]

    top_drivers = []
    for idx in top_indices:
        feature_name = feature_names[idx]
        shap_value   = float(shap_vals[idx])
        top_drivers.append({
            "feature"      : feature_name,
            "shap_value"   : round(shap_value, 6),
            "feature_value": feature_values.get(feature_name),
            "direction"    : "increases_fraud_risk" if shap_value > 0
                             else "decreases_fraud_risk",
        })
    return top_drivers


# ──────────────────────────────────────────────────────────────────
# MIDDLEWARE: Request Timing
# ──────────────────────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Inject X-Process-Time header into every response for latency tracking."""
    start_time = time.perf_counter()
    response   = await call_next(request)
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


# ──────────────────────────────────────────────────────────────────
# API ROUTES
# ──────────────────────────────────────────────────────────────────
@app.get(
    "/",
    include_in_schema=False,
)
async def root():
    """Redirect root to the fraud analyst console UI."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/ui")


@app.get(
    "/docs",
    include_in_schema=False,
)
async def custom_api_docs() -> HTMLResponse:
    """Serve a beautiful modern Scalar API Reference with no AI assistant."""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
      <head>
        <title>API Docs - FraudShield XAI</title>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap" rel="stylesheet">
        <style>
          * { box-sizing: border-box; }
          body { margin: 0; background: #0c0e14; font-family: 'Inter', sans-serif; }
          .topnav {
            position: sticky; top: 0; z-index: 9999;
            display: flex; align-items: center; justify-content: space-between;
            height: 52px; padding: 0 20px;
            background: rgba(12,14,20,0.95);
            border-bottom: 1px solid rgba(255,255,255,0.07);
            backdrop-filter: blur(12px);
          }
          .nav-brand { display: flex; align-items: center; gap: 10px; text-decoration: none; }
          .nav-icon {
            display: grid; place-items: center;
            width: 30px; height: 30px; border-radius: 7px;
            background: linear-gradient(135deg, #1d4ed8, #3b82f6); color: #fff;
          }
          .nav-title { font-size: 14px; font-weight: 800; color: #e8ecf5; }
          .nav-version {
            font-size: 9px; font-weight: 700; letter-spacing: 0.06em;
            text-transform: uppercase; color: #3b82f6;
            background: rgba(59,130,246,0.1); border: 1px solid rgba(59,130,246,0.3);
            border-radius: 4px; padding: 1px 5px; margin-left: 5px;
          }
          .nav-links { display: flex; gap: 4px; }
          .nav-link {
            padding: 5px 13px; border-radius: 999px;
            font-size: 13px; font-weight: 600; color: #b0b8d0;
            text-decoration: none; transition: background 0.15s, color 0.15s;
          }
          .nav-link:hover { background: rgba(255,255,255,0.06); color: #e8ecf5; }
          .nav-link.active { background: rgba(255,255,255,0.09); color: #e8ecf5; }
        </style>
      </head>
      <body>
        <nav class="topnav">
          <a href="/ui" class="nav-brand">
            <div class="nav-icon">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
              </svg>
            </div>
            <span class="nav-title">FraudShield <span class="nav-version">XAI</span></span>
          </a>
          <div class="nav-links">
            <a href="/ui" class="nav-link">Predict</a>
            <a href="/docs" class="nav-link active">API Docs</a>
            <a href="/metrics-ui" class="nav-link">Metrics</a>
          </div>
        </nav>

        <script id="api-reference" data-url="/openapi.json"></script>
        <script>
          var configuration = {
            theme: 'bluePlanet',
            darkMode: true,
            layout: 'modern',
            hideModels: false,
            searchHotKey: 'k',
            metaData: { title: 'FraudShield XAI \u2014 API Reference' }
          }
          document.getElementById('api-reference').dataset.configuration = JSON.stringify(configuration)
        </script>
        <script src="https://cdn.jsdelivr.net/npm/@scalar/api-reference"></script>
        <script>
          // Remove the Scalar "Ask AI" floating button after it renders
          (function hideScalarAI() {
            const SELECTORS = [
              '[data-testid="ai-button"]',
              '.ask-ai-button',
              '[class*="AiAssistant"]',
              '[class*="ai-assistant"]',
              'button[title*="AI"]',
              'button[aria-label*="AI"]',
              'button[aria-label*="Ask"]',
            ];
            function remove() {
              SELECTORS.forEach(s => {
                document.querySelectorAll(s).forEach(el => el.remove());
              });
            }
            // Run immediately and watch for future DOM changes
            remove();
            new MutationObserver(remove).observe(document.body, { childList: true, subtree: true });
          })();
        </script>
      </body>
    </html>
    """
    return HTMLResponse(html_content)


@app.get(
    "/metrics-ui",
    include_in_schema=False,
)
async def metrics_dashboard() -> FileResponse:
    """Serve the metrics dashboard UI."""
    metrics_path = STATIC_DIR / "metrics.html"
    if not metrics_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Metrics frontend assets are not available."
        )
    return FileResponse(metrics_path)


@app.get(
    "/ui",
    include_in_schema=False,
)
async def fraud_console() -> FileResponse:
    """Serve the lightweight browser interface."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Frontend assets are not available."
        )
    return FileResponse(index_path)


@app.get(
    "/health",
    include_in_schema=False,
    tags=["Health"],
    summary="Health check \u2014 confirms model artifacts are loaded and API is ready.",
    response_model=HealthResponse,
    responses={
        200: {"description": "Service is healthy and ready."},
        503: {"description": "Service is unavailable \u2014 artifacts not loaded."},
    }
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint for load balancer and Kubernetes probes.

    Returns HTTP 200 when the model is loaded and ready to serve;
    HTTP 503 when artifacts are missing or loading failed.
    """
    if not registry.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifacts are not loaded. Service is not ready."
        )

    return HealthResponse(
        status         = "healthy",
        model_ready    = registry.is_ready,
        version        = "1.0.0",
        model_metadata = {
            k: v for k, v in registry.metadata.items()
            if k in ["model_type", "n_features", "metrics",
                     "best_xgb_iteration", "optimal_threshold"]
        }
    )


@app.get(
    "/readyz",
    include_in_schema=False,
    tags=["Health"],
    summary="Kubernetes readiness probe.",
    status_code=200
)
async def readiness_probe() -> Dict[str, str]:
    """Minimal readiness probe for Kubernetes. Returns 200 when ready."""
    if not registry.is_ready:
        raise HTTPException(status_code=503, detail="Not ready")
    return {"status": "ready"}


@app.get(
    "/api-info",
    include_in_schema=False,
    tags=["Health"],
    summary="Returns server info including start time for the metrics dashboard.",
)
async def api_info() -> Dict[str, Any]:
    """Returns server metadata used by the metrics dashboard."""
    return {
        "version"          : "1.0.0",
        "server_start_time": _SERVER_START_TIME,
        "model_ready"      : registry.is_ready,
        "n_features"       : len(registry.feature_columns) if registry.is_ready else 0,
        "threshold"        : registry.threshold if registry.is_ready else None,
    }


@app.post(
    "/predict",
    tags=["Prediction"],
    summary="Predict fraud probability + return SHAP explanation.",
    response_model=PredictionResponse,
    responses={
        200: {"description": "Successful prediction with SHAP explanation."},
        422: {"description": "Validation error — invalid input payload."},
        503: {"description": "Model not loaded — service unavailable."},
        500: {"description": "Internal server error during inference."},
    }
)
async def predict(transaction: TransactionData) -> PredictionResponse:
    """
    Fraud prediction endpoint with real-time SHAP explainability.

    **Input:** A JSON body conforming to the `TransactionData` schema.

    **Output:**
    - `prediction_label`  : Human-readable verdict ("Fraud" / "Not Fraud")
    - `prediction_binary` : Machine-readable verdict (1 / 0)
    - `fraud_probability` : Calibrated probability score (0.0 – 1.0)
    - `shap_values`       : Per-feature SHAP contributions
    - `top_fraud_drivers` : Top 5 features ranked by |SHAP| magnitude

    **Note on SHAP values:** Positive SHAP → feature increases fraud risk.
    Negative SHAP → feature decreases fraud risk. All values sum to:
    `log_odds(prediction) - log_odds(base_rate)`.
    """
    # ── Guard: model not ready ──────────────────────────────────
    if not registry.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Please check server logs."
        )

    inference_start = time.perf_counter()

    try:
        # ── Step 1: Preprocess input ────────────────────────────
        df_input = _preprocess_input(transaction)
        logger.info(
            "Input preprocessed.",
            extra={"feature_shape": df_input.shape}
        )

        # ── Step 2: Model inference ─────────────────────────────
        fraud_prob = float(
            registry.model.predict_proba(df_input)[0, 1]
        )
        prediction_binary = int(fraud_prob >= registry.threshold)
        prediction_label  = "Fraud" if prediction_binary == 1 else "Not Fraud"

        # ── Step 3: SHAP explanation ────────────────────────────
        shap_vals, base_val = _compute_shap_explanation(df_input)

        shap_dict = {
            feature: round(float(shap_val), 6)
            for feature, shap_val in zip(registry.feature_columns, shap_vals)
        }

        # ── Step 4: Top drivers ─────────────────────────────────
        raw_feature_values = transaction.model_dump()
        top_drivers = _build_top_drivers(
            shap_vals    = shap_vals,
            feature_names = registry.feature_columns,
            feature_values= raw_feature_values,
            top_n        = 5
        )

        inference_ms = (time.perf_counter() - inference_start) * 1000

        logger.info(
            "Prediction complete.",
            extra={
                "fraud_probability"  : round(fraud_prob, 4),
                "prediction"         : prediction_label,
                "threshold"          : registry.threshold,
                "inference_ms"       : round(inference_ms, 2),
                "top_driver_feature" : top_drivers[0]["feature"] if top_drivers else None,
            }
        )

        return PredictionResponse(
            prediction_label   = prediction_label,
            prediction_binary  = prediction_binary,
            fraud_probability  = round(fraud_prob, 6),
            threshold_used     = registry.threshold,
            shap_values        = shap_dict,
            shap_base_value    = round(base_val, 6),
            top_fraud_drivers  = top_drivers,
            model_version      = registry.metadata.get("xgboost_version", "unknown"),
            processing_time_ms = round(inference_ms, 2),
        )

    except ValueError as exc:
        logger.error("Input validation/preprocessing failed.", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Preprocessing error: {exc}"
        ) from exc

    except Exception as exc:
        logger.error(
            "Unexpected error during inference.",
            extra={"error": str(exc), "type": type(exc).__name__}
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"An unexpected error occurred during inference: {type(exc).__name__}. "
                "Please check server logs."
            )
        ) from exc


# ──────────────────────────────────────────────────────────────────
# EXCEPTION HANDLERS
# ──────────────────────────────────────────────────────────────────
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Return structured JSON error responses for all HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error  = exc.detail,
            detail = str(exc.detail),
            code   = exc.status_code
        ).model_dump()
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler for unhandled exceptions — prevents stack trace leakage."""
    logger.error(
        "Unhandled exception.",
        extra={"error": str(exc), "path": request.url.path}
    )
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error  = "Internal Server Error",
            detail = "An unexpected error occurred. Please contact the API administrator.",
            code   = 500
        ).model_dump()
    )


# ──────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host        = "0.0.0.0",
        port        = int(os.getenv("PORT", 8000)),
        reload      = os.getenv("ENV", "production") == "development",
        log_level   = "info",
        access_log  = True,
    )
