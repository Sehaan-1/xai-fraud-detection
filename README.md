<!-- README.md -->

<div align="center">

# 🛡️ Real-Time Explainable AI (XAI) Engine
### Credit Card Fraud Detection with MLOps

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-FF6600?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io)
[![SHAP](https://img.shields.io/badge/SHAP-0.45.1-FF4B4B)](https://shap.readthedocs.io)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/deploy.yml)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**A production-grade, end-to-end MLOps system that detects credit card fraud in real time
and explains every prediction using SHAP — because black-box AI has no place in financial services.**

[Quick Start](#-quick-start) · [API Reference](#-api-reference) · [Architecture](#-system-architecture) · [Training](#-training-in-google-colab)

</div>

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [System Architecture](#-system-architecture)
3. [Repository Structure](#-repository-structure)
4. [Training in Google Colab (Phase 1 & 2)](#-training-in-google-colab)
5. [Running the API Locally](#-running-the-api-locally)
6. [Running with Docker](#-running-with-docker)
7. [API Reference](#-api-reference)
8. [CI/CD Pipeline](#-cicd-pipeline)
9. [Model Performance](#-model-performance)
10. [Design Decisions](#-design-decisions)
11. [GitHub Secrets Configuration](#-github-secrets-configuration)
12. [Roadmap](#-roadmap)

---

## 🎯 Project Overview

| Property | Value |
|---|---|
| **Problem** | Binary classification: Is a credit card transaction fraudulent? |
| **Dataset** | Highly imbalanced financial transactions (1.58% fraud rate) |
| **Model** | XGBoost + SMOTE (handles severe class imbalance) |
| **Explainability** | SHAP TreeExplainer — per-prediction feature attributions |
| **Serving** | FastAPI REST API with Pydantic validation |
| **Infrastructure** | Docker + AWS ECR + AWS EC2 |
| **CI/CD** | GitHub Actions (lint → test → build → deploy) |
| **Monitoring** | Prometheus metrics endpoint (`/metrics`) |

### Why This Problem?

A model that predicts "Not Fraud" for every transaction achieves **98.42% accuracy** — 
and is completely useless. This project demonstrates:

1. **Correct evaluation** using AUPRC, Precision, Recall (not accuracy)
2. **Imbalance handling** via SMOTE + `scale_pos_weight`
3. **Real-time explainability** — regulators and analysts need to know *why* a transaction
   was flagged, not just *that* it was flagged (see: EU GDPR Article 22, SR 11-7)
4. **Production-grade MLOps** — the model doesn't just work in a notebook; it runs reliably
   in a containerized, CI/CD-managed deployment

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     DATA SCIENCE LAYER (Colab)                      │
│                                                                     │
│  transactions.gz ──► Data Cleaning ──► Feature Engineering          │
│         │                                      │                    │
│         └──────────────────────────────────────▼                    │
│                               SMOTE ──► XGBoost Training            │
│                                              │                      │
│                            SHAP TreeExplainer ◄─┘                   │
│                                   │                                 │
│                    ┌──────────────┼──────────────┐                  │
│                    ▼              ▼              ▼                   │
│             xgboost_fraud   shap_explainer  label_encoders          │
│             _model.joblib   .joblib         .joblib                 │
└────────────────────┬──────────────┬──────────────┬──────────────────┘
                     │              │              │
                     ▼              ▼              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    SERVING LAYER (FastAPI + Docker)                 │
│                                                                     │
│   Client Request (JSON)                                             │
│         │                                                           │
│         ▼                                                           │
│   ┌─────────────┐    ┌──────────────┐    ┌──────────────────────┐   │
│   │  Pydantic   │───►│ Preprocess   │───►│  XGBoost.predict_   │   │
│   │ Validation  │    │ + Encode     │    │  proba()             │   │
│   └─────────────┘    └──────────────┘    └──────────┬───────────┘   │
│                                                     │               │
│                                          ┌──────────▼───────────┐   │
│                                          │  SHAP TreeExplainer  │   │
│                                          │  .explain()          │   │
│                                          └──────────┬───────────┘   │
│                                                     │               │
│         ◄───────────────────────────────────────────┘               │
│   JSON Response:                                                    │
│   { prediction, fraud_probability, shap_values, top_drivers }      │
<!-- README.md -->

<div align="center">

# 🛡️ Real-Time Explainable AI (XAI) Engine
### Credit Card Fraud Detection with MLOps

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-FF6600?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io)
[![SHAP](https://img.shields.io/badge/SHAP-0.45.1-FF4B4B)](https://shap.readthedocs.io)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub_Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/deploy.yml)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**A production-grade, end-to-end MLOps system that detects credit card fraud in real time
and explains every prediction using SHAP — because black-box AI has no place in financial services.**

[Quick Start](#-quick-start) · [API Reference](#-api-reference) · [Architecture](#-system-architecture) · [Training](#-training-in-google-colab)

</div>

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [System Architecture](#-system-architecture)
3. [Repository Structure](#-repository-structure)
4. [Training in Google Colab (Phase 1 & 2)](#-training-in-google-colab)
5. [Running the API Locally](#-running-the-api-locally)
6. [Running with Docker](#-running-with-docker)
7. [API Reference](#-api-reference)
8. [CI/CD Pipeline](#-cicd-pipeline)
9. [Model Performance](#-model-performance)
10. [Design Decisions](#-design-decisions)
11. [GitHub Secrets Configuration](#-github-secrets-configuration)
12. [Roadmap](#-roadmap)

---

## 🎯 Project Overview

| Property | Value |
|---|---|
| **Problem** | Binary classification: Is a credit card transaction fraudulent? |
| **Dataset** | Highly imbalanced financial transactions (1.58% fraud rate) |
| **Model** | XGBoost + SMOTE (handles severe class imbalance) |
| **Explainability** | SHAP TreeExplainer — per-prediction feature attributions |
| **Serving** | FastAPI REST API with Pydantic validation |
| **Infrastructure** | Docker + AWS ECR + AWS EC2 |
| **CI/CD** | GitHub Actions (lint → test → build → deploy) |
| **Monitoring** | Prometheus metrics endpoint (`/metrics`) |

### Why This Problem?

A model that predicts "Not Fraud" for every transaction achieves **98.42% accuracy** — 
and is completely useless. This project demonstrates:

1. **Correct evaluation** using AUPRC, Precision, Recall (not accuracy)
2. **Imbalance handling** via SMOTE + `scale_pos_weight`
3. **Real-time explainability** — regulators and analysts need to know *why* a transaction
   was flagged, not just *that* it was flagged (see: EU GDPR Article 22, SR 11-7)
4. **Production-grade MLOps** — the model doesn't just work in a notebook; it runs reliably
   in a containerized, CI/CD-managed deployment

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     DATA SCIENCE LAYER (Colab)                      │
│                                                                     │
│  transactions.gz ──► Data Cleaning ──► Feature Engineering          │
│         │                                      │                    │
│         └──────────────────────────────────────▼                    │
│                               SMOTE ──► XGBoost Training            │
│                                              │                      │
│                            SHAP TreeExplainer ◄─┘                   │
│                                   │                                 │
│                    ┌──────────────┼──────────────┐                  │
│                    ▼              ▼              ▼                   │
│             xgboost_fraud   shap_explainer  label_encoders          │
│             _model.joblib   .joblib         .joblib                 │
└────────────────────┬──────────────┬──────────────┬──────────────────┘
                     │              │              │
                     ▼              ▼              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    SERVING LAYER (FastAPI + Docker)                 │
│                                                                     │
│   Client Request (JSON)                                             │
│         │                                                           │
│         ▼                                                           │
│   ┌─────────────┐    ┌──────────────┐    ┌──────────────────────┐   │
│   │  Pydantic   │───►│ Preprocess   │───►│  XGBoost.predict_   │   │
│   │ Validation  │    │ + Encode     │    │  proba()             │   │
│   └─────────────┘    └──────────────┘    └──────────┬───────────┘   │
│                                                     │               │
│                                          ┌──────────▼───────────┐   │
│                                          │  SHAP TreeExplainer  │   │
│                                          │  .explain()          │   │
│                                          └──────────┬───────────┘   │
│                                                     │               │
│         ◄───────────────────────────────────────────┘               │
│   JSON Response:                                                    │
│   { prediction, fraud_probability, shap_values, top_drivers }      │
└─────────────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  INFRASTRUCTURE LAYER (AWS)                         │
│                                                                     │
│   GitHub Push ──► GitHub Actions CI/CD                             │
│        │                │                                           │
│        │         ┌──────▼──────┐                                    │
│        │         │   Pytest    │  (lint → test → build → deploy)    │
│        │         └──────┬──────┘                                    │
│        │                │                                           │
│        │         ┌──────▼──────┐                                    │
│        │         │ Docker Build│                                    │
│        │         │ + ECR Push  │                                    │
│        └─────────┴──────┬──────┘                                    │
│                         │                                           │
│                  ┌──────▼──────┐                                    │
│                  │  AWS EC2    │ ◄── SSH Deploy + Health Check       │
│                  │  Container  │                                    │
│                  └─────────────┘                                    │
│                        │                                           │
│                  ┌─────▼──────┐                                    │
│                  │ Prometheus │ /metrics endpoint                   │
│                  └────────────┘                                    │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Repository Structure

```
xai-fraud-detection/
│
├── fraud_model_training.ipynb   # Phase 1 & 2: Full training pipeline (Colab)
│
├── app/
│   ├── __init__.py              # Package init
│   ├── main.py                  # FastAPI application (endpoints, schemas, logic)
│   ├── static/                  # Frontend assets served at /static
│   │   ├── index.html           # Predict Console UI  (/ui)
│   │   ├── metrics.html         # Metrics Dashboard UI (/metrics-ui)
│   │   ├── styles.css           # Shared dark-mode design system
│   │   └── app.js               # Frontend logic (fetch, SHAP charts, health polling)
│   └── models/                  # ← Place Colab artifacts here (gitignored)
│       ├── xgboost_fraud_model.joblib
│       ├── shap_explainer.joblib
│       ├── label_encoders.joblib
│       ├── feature_columns.joblib
│       ├── optimal_threshold.joblib
│       └── model_metadata.json
│
├── tests/
│   ├── __init__.py
│   └── test_api.py              # Pytest suite (30+ tests, mocked artifacts)
│
├── Dockerfile                   # Multi-stage production Docker image
├── docker-compose.yml           # Local dev stack with health checks
├── requirements.txt             # Pinned Python dependencies
│
├── .github/
│   └── workflows/
│       └── deploy.yml           # CI/CD: lint → test → ECR push → EC2 deploy
│
├── .gitignore
├── .dockerignore
└── README.md                    # This file
```

---

## 🧪 Training in Google Colab

### Prerequisites

- A Google account with Colab access
- The `transactions.gz` dataset

### Step-by-Step Instructions

**1. Open the notebook in Colab**
```
File → Open notebook → Upload → fraud_model_training.ipynb
```
Or use the direct Colab link (if hosted on GitHub):
```
https://colab.research.google.com/github/<your-username>/xai-fraud-detection/blob/main/fraud_model_training.ipynb
```

**2. Upload the dataset**

Either upload directly to the Colab session:
```python
from google.colab import files
files.upload()   # Select transactions.gz
```

Or mount Google Drive (recommended for large files):
```python
from google.colab import drive
drive.mount('/content/drive')
DATA_PATH = "/content/drive/MyDrive/capstone_data/transactions.gz"
```

**3. Run all cells in order**

```
Runtime → Run all  (Ctrl+F9)
```

Expected total runtime: **15–25 minutes** on a Colab GPU/CPU instance.

**4. Download the artifacts**

The final notebook cell creates `model_artifacts.zip`. Click the download prompt  
or run:
```python
from google.colab import files
files.download("model_artifacts.zip")
```

**5. Place artifacts in the local project**

```bash
# In your local project root:
unzip model_artifacts.zip -d app/models/
ls app/models/
# xgboost_fraud_model.joblib  shap_explainer.joblib
# label_encoders.joblib       feature_columns.joblib
# optimal_threshold.joblib    model_metadata.json
```

> ⚠️ **Security Note:** Never commit model artifacts to Git. They are gitignored by default.  
> Use S3 or GitHub Artifacts for production artifact storage.

---

## ⚡ Running the API Locally

### Without Docker (Development Mode)

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/xai-fraud-detection.git
cd xai-fraud-detection

# 2. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place model artifacts (from Colab) into app/models/

# 5. Run the API in development mode
ENV=development python -m app.main

# Or with uvicorn directly:
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 6. Verify
curl http://localhost:8000/health
```

**Analyst Console (Predict):**  
Open http://localhost:8000/ui — a dark-mode fraud analyst console. Fill in transaction
fields (or click **Typical / High Risk** to auto-fill), hit **Analyze Transaction**, and
see the fraud verdict, probability score, threshold marker, and top SHAP drivers rendered
as an interactive bar chart.

**Interactive API Docs:**  
Open http://localhost:8000/docs — powered by **Scalar** (modern dark-mode API reference).
Includes a live "Try it out" panel with auto-generated code snippets in Python, cURL,
Node.js, and more.

**Real-Time Metrics Dashboard:**  
Open http://localhost:8000/metrics-ui — live telemetry dashboard showing total requests,
success/error counts, server start time, and a per-endpoint breakdown table.
Auto-refreshes every 5 seconds by parsing the Prometheus `/metrics` feed.

---

## 🐳 Running with Docker

### Build the Image

```bash
docker build -t xai-fraud-engine:latest .
```

### Run the Container

```bash
docker run -d \
  --name xai-fraud-engine \
  -p 8000:8000 \
  -v "$(pwd)/app/models:/app/app/models:ro" \
  -e ENV=production \
  xai-fraud-engine:latest
```

**Key flags explained:**
- `-v $(pwd)/app/models:/app/app/models:ro` — Mount model artifacts as read-only volume  
  (artifacts stay outside the image for security & updatability)
- `-e ENV=production` — Sets production mode (disables hot reload)
- `--restart unless-stopped` — Add this for auto-restart on EC2

### Verify the Container

```bash
# Health check
curl http://localhost:8000/health

# View logs
docker logs xai-fraud-engine --follow

# Open Swagger UI
open http://localhost:8000/docs
```

### Docker Compose (Optional — for local dev with monitoring)

```yaml
# docker-compose.yml (create this file if needed)
version: "3.9"
services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./app/models:/app/app/models:ro
    environment:
      - ENV=development
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/readyz"]
      interval: 30s
      retries: 3
```

```bash
docker compose up --build
```

---

## 📡 API Reference

### Base URL

| Environment | URL |
|---|---|
| Local | `http://localhost:8000` |
| Docker | `http://localhost:8000` |
| Production (EC2) | `http://<EC2_HOST>:8000` |

---

### Endpoints Summary

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Redirects to `/ui` |
| `GET` | `/ui` | 🖥️ Predict Console — dark-mode fraud analyst UI |
| `GET` | `/docs` | 📖 Scalar API Reference (interactive, dark mode) |
| `GET` | `/metrics-ui` | 📊 Real-time metrics dashboard |
| `GET` | `/health` | Full health check with model metadata |

---

<div align="center">

**Built with ❤️ as an MLOps Capstone Project**

*Real predictions. Real explanations. Production-ready.*

</div>
