---
title: WQF7009 XAI for Heart Disease
emoji: 🚀
colorFrom: purple
colorTo: green
sdk: gradio
sdk_version: 6.3.0
app_file: app.py
pinned: false
license: mit
short_description: 'Explainable AI in Healthcare: Heart Disease Prediction'
---

# Explainable AI in Healthcare: Heart Disease Prediction

An explainable AI (XAI) project for heart disease prediction using XGBoost, SHAP, and counterfactual explanations with DiCE. This project demonstrates how different XAI methods can be tailored to various stakeholder needs in healthcare.

## Getting Started

### Prerequisites

- Python 3.12 or higher
- [uv](https://github.com/astral-sh/uv) package manager (recommended) or pip

### Setup

Install the dev dependencies:

```bash
uv sync --dev
```

### Development

Use jupyter lab/notebook for development:

```bash
# Do this
.venv/Scripts/activate  # On Windows
source .venv/bin/activate  # On macOS/Linux
jupyter lab # jupyter notebook

# Or this
uv run jupyter lab  # uv run jupyter notebook
```

Or use any IDE/text editor :)

### Running the Application Locally

Launch the interactive Gradio web application:

```bash
uv run python app.py
```

The application will start a local web server (typically at `http://127.0.0.1:7860`). Open the URL in your browser to access the interactive interface.

### Deploying to Hugging Face Spaces

The app is also deployed on HF Spaces. Check it out here: `https://huggingface.co/spaces/jherng/wqf7009-heart-disease`

## Project Overview

This project is part of the **WQF7009 Explainable Artificial Intelligence** course alternative assessment. It focuses on building a transparent and interpretable machine learning system for heart disease prediction that provides explanations tailored to different stakeholders:

- **Patients**: Actionable recommendations to reduce risk
- **Clinicians**: Local explanations matching clinical reasoning
- **Engineers**: Technical insights into model behavior
- **Governance/Auditors**: Global model transparency and fairness analysis

## Project Structure

```bash
wqf7009-heart-disease/
├── data/
│   └── heart_disease_uci.csv          # Heart disease dataset from Kaggle
├── docs/
│   ├── outputs/*                        # Generated visualizations
│   └── wqf7009_prelim_presentation.pdf  # Slide Deck
├── models/
│   ├── best_model.joblib              # Trained XGBoost model pipeline
│   └── app_assets.joblib              # Preprocessed data and metadata
├── notebooks/
│   └── solution.ipynb                  # Model training and XAI analysis
├── app.py                              # Gradio web application (entry point)
├── requirements.txt                    # Python dependencies for Spaces
├── pyproject.toml                      # Project dependencies (for local dev)
├── uv.lock                             # Dependency lock file
└── README.md                           # This file
```

The `notebooks/solution.ipynb` contains:

- **Task 2: Model Building & Evaluation**
  - Exploratory Data Analysis (EDA)
  - Data preprocessing and feature engineering
  - Model selection and hyperparameter tuning
  - Cross-validation and evaluation metrics

- **Task 3: XAI Method Selection & Application**
  - XAI method categorization and justification
  - SHAP global and local explanations
  - Counterfactual explanation generation
  - Interpretation of positive and negative cases

You can find the rest of Task 1 and Task 4 deliverables in the `docs/` folder.

## References

- [Heart Disease UCI Dataset](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
- [SHAP](https://shap.readthedocs.io/en/latest/)
- [DiCE-ML](https://github.com/interpretml/DiCE)
