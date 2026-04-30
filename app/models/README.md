# app/models/

This directory holds the trained ML artifacts exported from the Google Colab notebook.

## Required Files

| File | Description |
|---|---|
| `xgboost_fraud_model.joblib` | Trained XGBoost classifier |
| `shap_explainer.joblib` | SHAP TreeExplainer built on the trained model |
| `label_encoders.joblib` | Fitted LabelEncoders for categorical features |
| `feature_columns.joblib` | Ordered list of feature names (training order) |
| `optimal_threshold.joblib` | Optimal classification threshold (max-F1) |
| `model_metadata.json` | Model config, version, and evaluation metrics |

## How to Populate

1. Run all cells in `fraud_model_training.ipynb` (Google Colab)
2. Download `model_artifacts.zip` from Colab
3. `unzip model_artifacts.zip -d app/models/`

## Security Note

These files are gitignored. Never commit model artifacts to version control.
For production, store in AWS S3 and download at container startup or via volume mount.