# tests/test_api.py
"""
Placeholder Test Suite for the XAI Fraud Detection API.
=======================================================
Tests cover:
  - Health check endpoint
  - Input schema validation
  - Prediction endpoint (mocked model artifacts)
  - Error handling

Run with:  pytest tests/ -v
"""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

# ──────────────────────────────────────────────────────────────────
# SAMPLE PAYLOAD
# ──────────────────────────────────────────────────────────────────
VALID_PAYLOAD: Dict[str, Any] = {
    "transactionAmount"     : 149.99,
    "transactionType"       : "PURCHASE",
    "posEntryMode"          : "05",
    "posConditionCode"      : "00",
    "merchantCountryCode"   : "US",
    "acqCountry"            : "US",
    "transactionHour"       : 14,
    "transactionDayOfWeek"  : 2,
    "transactionMonth"      : 6,
    "transactionYear"       : 2024,
    "isWeekend"             : 0,
    "isLateNight"           : 0,
    "cvvMatch"              : 1,
    "accountAgeDays"        : 730.0,
    "daysSinceAddressChange": 365.0,
    "daysUntilExpiry"       : 540.0,
    "isCardExpired"         : 0,
    "logTransactionAmount"  : 5.0116,
}

FRAUD_PAYLOAD: Dict[str, Any] = {
    **VALID_PAYLOAD,
    "cvvMatch"              : 0,       # CVV mismatch — fraud signal
    "transactionHour"       : 3,       # Late night
    "isLateNight"           : 1,
    "accountAgeDays"        : 2.0,     # Brand new account
    "isCardExpired"         : 1,       # Expired card
    "transactionAmount"     : 9999.99,
    "logTransactionAmount"  : 9.2104,
}


# ──────────────────────────────────────────────────────────────────
# FIXTURES
# ──────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def mock_registry():
    """
    Patch the ModelRegistry with mock artifacts so tests run
    without actual .joblib files present.
    """
    # Mock feature columns matching VALID_PAYLOAD keys
    mock_features = list(VALID_PAYLOAD.keys())

    # Mock XGBoost model
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = np.array([[0.97, 0.03]])  # Low fraud prob

    # Mock SHAP explainer result
    mock_shap_values             = MagicMock()
    mock_shap_values.values      = np.random.uniform(-0.1, 0.1, (1, len(mock_features)))
    mock_shap_values.base_values = np.array([-2.5])

    mock_explainer = MagicMock()
    mock_explainer.return_value  = mock_shap_values

    # Mock label encoders
    mock_le = MagicMock()
    mock_le.classes_ = np.array(["PURCHASE", "REVERSAL", "Unknown"])
    mock_le.transform.return_value = np.array([0])

    mock_label_encoders = {
        "transactionType"     : mock_le,
        "posEntryMode"        : mock_le,
        "posConditionCode"    : mock_le,
        "merchantCountryCode" : mock_le,
        "acqCountry"          : mock_le,
    }

    with patch("app.main.registry") as mock_reg:
        mock_reg.is_ready        = True
        mock_reg.model           = mock_model
        mock_reg.explainer       = mock_explainer
        mock_reg.label_encoders  = mock_label_encoders
        mock_reg.feature_columns = mock_features
        mock_reg.threshold       = 0.5
        mock_reg.metadata        = {"xgboost_version": "2.0.3"}
        yield mock_reg


@pytest.fixture(scope="module")
def client(mock_registry):
    """Create a TestClient with mocked model registry."""
    from app.main import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ──────────────────────────────────────────────────────────────────
# TESTS: Root & Health
# ──────────────────────────────────────────────────────────────────
class TestRootEndpoint:
    def test_root_returns_200(self, client):
        response = client.get("/")
        assert response.status_code == 200

    def test_root_contains_service_name(self, client):
        data = response = client.get("/").json()
        assert "Real-Time XAI Fraud Detection Engine" in data["service"]

    def test_root_lists_predict_endpoint(self, client):
        data = client.get("/").json()
        assert "/predict" in data.values()

    def test_root_lists_ui_endpoint(self, client):
        data = client.get("/").json()
        assert data["ui"] == "/ui"

    def test_ui_serves_frontend(self, client):
        response = client.get("/ui")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Fraud Review Console" in response.text


class TestHealthEndpoint:
    def test_health_returns_200_when_model_ready(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_schema(self, client):
        data = client.get("/health").json()
        assert "status" in data
        assert "model_ready" in data
        assert data["model_ready"] is True

    def test_readiness_probe(self, client):
        response = client.get("/readyz")
        assert response.status_code == 200

    def test_health_when_model_not_ready(self, client):
        """Simulate model not loaded — expect 503."""
        from app.main import registry as real_registry
        original_state = real_registry.is_ready
        try:
            real_registry.is_ready = False
            response = client.get("/health")
            assert response.status_code == 503
        finally:
            real_registry.is_ready = original_state


# ──────────────────────────────────────────────────────────────────
# TESTS: Input Validation
# ──────────────────────────────────────────────────────────────────
class TestInputValidation:
    def test_missing_required_field_returns_422(self, client):
        """Payload missing 'transactionAmount' must return 422."""
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "transactionAmount"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_negative_transaction_amount_returns_422(self, client):
        payload = {**VALID_PAYLOAD, "transactionAmount": -50.0}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_invalid_hour_returns_422(self, client):
        payload = {**VALID_PAYLOAD, "transactionHour": 25}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_invalid_month_returns_422(self, client):
        payload = {**VALID_PAYLOAD, "transactionMonth": 13}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_invalid_cvv_match_returns_422(self, client):
        payload = {**VALID_PAYLOAD, "cvvMatch": 5}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_empty_payload_returns_422(self, client):
        response = client.post("/predict", json={})
        assert response.status_code == 422

    def test_excessively_large_amount_returns_422(self, client):
        payload = {**VALID_PAYLOAD, "transactionAmount": 2_000_000.0}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422


# ──────────────────────────────────────────────────────────────────
# TESTS: Prediction Endpoint
# ──────────────────────────────────────────────────────────────────
class TestPredictEndpoint:
    def test_valid_payload_returns_200(self, client):
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200

    def test_response_contains_prediction_label(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        assert "prediction_label" in data
        assert data["prediction_label"] in ["Fraud", "Not Fraud"]

    def test_response_contains_fraud_probability(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        assert "fraud_probability" in data
        prob = data["fraud_probability"]
        assert 0.0 <= prob <= 1.0

    def test_response_contains_shap_values(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        assert "shap_values" in data
        assert isinstance(data["shap_values"], dict)
        assert len(data["shap_values"]) > 0

    def test_response_contains_top_fraud_drivers(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        assert "top_fraud_drivers" in data
        drivers = data["top_fraud_drivers"]
        assert isinstance(drivers, list)
        assert len(drivers) <= 5
        for driver in drivers:
            assert "feature" in driver
            assert "shap_value" in driver
            assert "direction" in driver

    def test_response_contains_processing_time(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        assert "processing_time_ms" in data
        assert data["processing_time_ms"] >= 0

    def test_shap_base_value_is_float(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        assert isinstance(data["shap_base_value"], float)

    def test_threshold_value_in_response(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        assert "threshold_used" in data
        assert 0.0 < data["threshold_used"] < 1.0

    def test_prediction_binary_matches_label(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        binary = data["prediction_binary"]
        label  = data["prediction_label"]
        assert (binary == 1 and label == "Fraud") or \
               (binary == 0 and label == "Not Fraud")

    def test_content_type_is_json(self, client):
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert "application/json" in response.headers["content-type"]


# ──────────────────────────────────────────────────────────────────
# TESTS: Service Unavailable
# ──────────────────────────────────────────────────────────────────
class TestServiceUnavailable:
    def test_predict_returns_503_when_model_not_ready(self, client):
        """When model is not loaded, /predict must return 503."""
        from app.main import registry as real_registry
        original_state = real_registry.is_ready
        try:
            real_registry.is_ready = False
            response = client.post("/predict", json=VALID_PAYLOAD)
            assert response.status_code == 503
        finally:
            real_registry.is_ready = original_state
