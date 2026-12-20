# Zomato Order Intelligence Platform

An end-to-end AI/ML capstone project that builds an intelligent order analytics and decision-support platform for a fictional food-delivery business.

The platform combines machine learning, customer intelligence, retrieval-based support, API serving, monitoring and responsible AI practices.

> **Note:** All project data is synthetic and generated using seed 2026. No real Zomato customer or transaction data is used.

## Project Overview

The project is organized into five major parts:

| Part | Component | Status |
|---|---|---|
| A | Data generation, cleaning, EDA and statistical analysis | Complete |
| B | ETA regression and cancellation-risk prediction | Complete |
| B – Neural challenger | PyTorch cancellation-risk neural network | Complete |
| C | Customer segmentation, anomaly detection and recommendation | Complete |
| D | Retrieval-based support assistant, triage and guardrails | Complete with fallback limitations |
| E | API serving, monitoring, drift and responsible AI | Complete |

## Key Features

- Delivery-time prediction using a shared training and serving feature pipeline.
- Cancellation-risk prediction using cost-sensitive machine learning.
- PyTorch neural-network challenger evaluated against XGBoost.
- Customer segmentation using clustering.
- Abnormal-order detection using statistical and machine-learning approaches.
- Collaborative-filtering restaurant recommendations.
- Retrieval-based support assistant with input and output guardrails.
- FastAPI endpoints for predictions and support.
- Monitoring, latency metrics, feature drift detection and release gates.
- Fairness analysis, model cards and human-oversight policies.

## Model Results

### ETA prediction

| Metric | Result |
|---|---:|
| Test RMSE | 5.5775 minutes |
| Test MAE | 4.1439 minutes |
| Test R² | 0.857 |

Saved model: `models/eta_pipeline.joblib`

### Cancellation-risk prediction

The selected XGBoost model uses class weighting and a cost-sensitive threshold.

| Metric | Result |
|---|---:|
| Test PR-AUC | 0.336563 |
| Recall | 0.5605 |
| Precision | 0.2304 |
| Selected threshold | 0.62 |
| Cost per 1,000 orders | INR 5,305.18 |

Saved artifacts:
- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`

### PyTorch neural challenger

A feed-forward neural network was trained and evaluated against the selected XGBoost cancellation model.

| Metric | XGBoost | PyTorch MLP |
|---|---:|---:|
| Test PR-AUC | 0.336563 | 0.299967 |
| Recall | 0.5605 | 0.6242 |
| Precision | 0.2304 | 0.1903 |
| Cost per 1,000 orders | INR 5,305.18 | INR 5,574.83 |

The XGBoost model remains the selected model based on the evaluated business-cost objective. The neural network serves as a challenger model.

### Customer intelligence

- Three customer segments identified.
- Anomaly detection evaluated using multiple methods.
- Item-based collaborative filtering RMSE: 1.0055.
- Global-mean baseline RMSE: 1.1751.

## Technology Stack

- Python
- NumPy and Pandas
- Scikit-learn
- XGBoost
- PyTorch
- SHAP
- ChromaDB
- FastAPI
- Uvicorn
- TF-IDF retrieval
- PowerShell and Git

## Repository Structure

```text
.
├── app/
├── data/
├── docs/
├── experiments/
├── guardrails/
├── mlops/
├── models/
├── prompts/
├── reports/
├── scripts/
├── src/
├── tests/
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## Installation

Run from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set the environment variables for the tested fallback configuration:

```powershell
$env:PYTHONPATH="."
$env:LLM_BACKEND="stub"
$env:EMBED_BACKEND="tfidf"
```

## Reproducing the Project

Run the project scripts from the repository root in the appropriate dependency order:

```powershell
python data/generate_data.py
python scripts/partA_data_audit.py
python scripts/partB_eta.py
python scripts/partB_cancel.py
python scripts/partB_neural.py
python scripts/partC_customer_intelligence.py
python scripts/partD_build_index.py
python scripts/partD_retrieval.py
python scripts/partD_triage.py
python scripts/partD_guardrails.py
python scripts/partD_evaluate.py
python scripts/partE_responsible_ai.py
python scripts/partE_drift.py
python scripts/partE_verification.py
python scripts/partE_report.py
```

The scripts generate reports and model artifacts under their respective folders.

## Running the API

```powershell
$env:PYTHONPATH="."
$env:LLM_BACKEND="stub"
$env:EMBED_BACKEND="tfidf"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs` for interactive API documentation.

### Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome |
| GET | `/health` | Health check |
| GET | `/info` | Model and service information |
| POST | `/predict/eta` | Delivery-time prediction |
| POST | `/predict/cancel-risk` | Cancellation-risk prediction |
| POST | `/support/ask` | Support assistant |
| GET | `/metrics` | Monitoring metrics |

## Testing and Verification

Run:

```powershell
python tests/api_checks.py
```

The API checks passed, including:
- Endpoint availability and response validation.
- Invalid-input rejection.
- Agreement between API and offline predictions on five test orders.
- Prompt-injection refusal.
- Monitoring metrics with zero errors.

The Part E verification script also tested passing and deliberately failing release-gate scenarios.

## MLOps and Responsible AI

The platform includes:

- Prediction monitoring and structured logs.
- Latency tracking with P50, P95 and P99 metrics.
- Population Stability Index (PSI) drift analysis.
- City-wise fairness evaluation.
- Model cards for ETA and cancellation risk.
- Cost-sensitive thresholds and human-oversight bands.
- Documented design decisions and verification evidence.

## Implementation Limitations

Transparency about the tested implementation:

- All data is synthetic.
- The support assistant uses a deterministic stub fallback.
- TF-IDF cosine similarity is used instead of a downloaded sentence-embedding model.
- The cross-encoder was unavailable, so the corresponding reranking comparison falls back to the preceding result.
- Real Qwen, MiniLM and cross-encoder execution has not been verified.
- Dockerfile and Docker configuration are included, but Docker build and runtime have not been verified.
- A fresh-clone execution of every reproduction command has not been completed.

## Reports and Documentation

Detailed analysis is available in:

- `reports/partA_data_audit.md`
- `reports/partB_*.md`
- `reports/partC_customer_intelligence.md`
- `reports/partD_support_assistant.md`
- `reports/partE_serving_and_responsible_ai.md`
- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`
- `docs/decisions.md`
- `docs/verification_log.md`

## Future Improvements

- Validate the full reproduction workflow from a fresh clone.
- Evaluate real embedding and language models.
- Integrate and test cross-encoder reranking.
- Verify container build and deployment.
- Extend monitoring and fairness evaluation with additional data.

**Project:** Zomato Order Intelligence Platform
**Type:** AI/ML Capstone Project
**Data:** Synthetic
**Repository:** https://github.com/RashiKawatra/zomato-order-intelligence
