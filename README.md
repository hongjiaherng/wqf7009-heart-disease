---
title: Wqf7009 Heart Disease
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

Check out the configuration reference at <https://huggingface.co/docs/hub/spaces-config-reference>

# Explainable AI in Healthcare: Heart Disease Prediction

A comprehensive explainable AI (XAI) project for heart disease prediction using XGBoost, SHAP, and counterfactual explanations. This project demonstrates how different XAI methods can be tailored to various stakeholder needs in healthcare.

## 📋 Project Overview

This project is part of the **WQF7009 Explainable Artificial Intelligence** course alternative assessment. It focuses on building a transparent and interpretable machine learning system for heart disease prediction that provides explanations tailored to different stakeholders:

- **Patients**: Actionable recommendations to reduce risk
- **Clinicians**: Local explanations matching clinical reasoning
- **Engineers**: Technical insights into model behavior
- **Governance/Auditors**: Global model transparency and fairness analysis

## 🏗️ Project Structure

```
wqf7009-heart-disease/
├── data/
│   └── heart_disease_uci.csv          # Heart disease dataset
├── docs/
│   ├── outputs/                        # Generated visualizations
│   │   ├── shap_global_bar.png
│   │   ├── shap_global_beeswarm.png
│   │   ├── shap_local_waterfall_positive.png
│   │   ├── shap_local_waterfall_negative.png
│   │   ├── xai_pipeline.png
│   │   └── mock_dashboard.png
│   └── wqf7009_prelim_presentation.pdf # Preliminary presentation
├── models/
│   ├── best_model.joblib              # Trained XGBoost model pipeline
│   └── app_assets.joblib              # Preprocessed data and metadata
├── notebooks/
│   └── solution.ipynb                 # Model training and XAI analysis
├── app.py                              # Gradio web application (entry point)
├── requirements.txt                    # Python dependencies for Spaces
├── pyproject.toml                      # Project dependencies (for local dev)
├── uv.lock                             # Dependency lock file
└── README.md                           # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.12 or higher
- [uv](https://github.com/astral-sh/uv) package manager (recommended) or pip

### Installation

1. **Clone the repository** (if applicable) or navigate to the project directory:

   ```bash
   cd wqf7009-heart-disease
   ```

2. **Install dependencies using uv** (recommended):

   ```bash
   uv sync
   ```

   Or using pip:

   ```bash
   pip install -r requirements.txt
   ```

3. **Install development dependencies** (for Jupyter notebook support):

   ```bash
   uv sync --group dev
   ```

### Running the Application Locally

Launch the interactive Gradio web application:

```bash
python app.py
```

The application will start a local web server (typically at `http://127.0.0.1:7860`). Open the URL in your browser to access the interactive interface.

### Deploying to Hugging Face Spaces

This application is ready to deploy on [Hugging Face Spaces](https://huggingface.co/spaces). Here's how:

1. **Create a new Space on Hugging Face**:
   - Go to [huggingface.co/spaces](https://huggingface.co/spaces)
   - Click "Create new Space"
   - Choose a name and select **Gradio** as the SDK
   - Set visibility (public/private) and click "Create Space"

2. **Push your code to the Space**:

   ```bash
   # Initialize git if not already done
   git init
   git add .
   git commit -m "Initial commit for HF Spaces"
   
   # Add your Hugging Face Space as remote
   git remote add origin https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME
   
   # Push to Spaces
   git push -u origin main
   ```

   Or use the Hugging Face CLI:

   ```bash
   pip install huggingface_hub
   huggingface-cli login
   git clone https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME
   # Copy your files to the cloned directory
   cd YOUR_SPACE_NAME
   git add .
   git commit -m "Deploy app"
   git push
   ```

3. **Required files for Spaces**:
   - ✅ `app.py` - Main Gradio application (already configured)
   - ✅ `requirements.txt` - Python dependencies (already created)
   - ✅ `models/` directory - Model files (make sure to commit these)
   - ✅ `data/` directory - Dataset (if needed by the app)

4. **Important Notes**:
   - The app will automatically build and deploy when you push
   - Model files in `models/` should be committed to the repository
   - The Space will use `app.py` as the entry point automatically
   - Build logs are available in the Space's "Logs" tab

Your app will be live at: `https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME`

## 📊 Features

### Interactive Web Application

The Gradio application provides:

- **Role-based Explanations**: Tailored explanations for different stakeholders
- **Local SHAP Explanations**: Patient-level feature importance via waterfall plots
- **Global SHAP Explanations**: Population-level feature importance analysis
- **Counterfactual Explanations**: Actionable recommendations using DiCE
- **Model Performance Metrics**: Confusion matrix and classification reports
- **Patient Data Input**: Load example patients or enter custom values

### XAI Methods Implemented

1. **SHAP (SHapley Additive exPlanations)**
   - **Global Explanations**: Bar plots and beeswarm plots showing feature importance across the dataset
   - **Local Explanations**: Waterfall plots explaining individual predictions
   - **Categorization**: Model-agnostic, post-hoc, local and global

2. **Counterfactual Explanations (DiCE)**
   - **Actionable Recommendations**: Generate alternative scenarios that would change the prediction
   - **Feature Constraints**: Respects non-actionable features (age, sex, chest pain type)
   - **Categorization**: Model-agnostic, post-hoc, local

## 📓 Notebook Analysis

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

To run the notebook:

```bash
cd notebooks
jupyter notebook solution.ipynb
```

Or using VS Code / Cursor, simply open the notebook file.

## 🔬 Model Details

- **Algorithm**: XGBoost Classifier
- **Preprocessing**:
  - Numerical features: Median imputation
  - Categorical features: Mode imputation, One-Hot Encoding
- **Evaluation**: Train-test split with comprehensive metrics (accuracy, precision, recall, F1, ROC-AUC)

## 📁 File Organization

### Models Directory (`models/`)

- Contains trained model artifacts and preprocessed data
- `best_model.joblib`: Complete pipeline (preprocessor + classifier)
- `app_assets.joblib`: Training/test data and metadata for the web app

### Notebooks Directory (`notebooks/`)

- Contains the main analysis notebook
- All model training and XAI analysis code

### Data Directory (`data/`)

- Contains the original dataset
- Heart Disease UCI dataset with 920 samples and 16 features

### Documentation Directory (`docs/`)

- Contains generated visualizations and presentation materials
- Output images from SHAP and other XAI analyses

## 🎯 Assessment Tasks

This project fulfills the following assessment components:

- **Task 1**: XAI-Driven Solution Proposal (20%)
  - Background and stakeholder analysis
  - XAI strategy justification
  - Impact analysis and workflow diagram
  - See `docs/wqf7009_prelim_presentation.pdf`

- **Task 2**: Model Building & Evaluation (5%)
  - Dataset description and EDA
  - Model selection with hyperparameter tuning
  - Evaluation metrics
  - See `notebooks/solution.ipynb`

- **Task 3**: XAI Method Selection & Application (10%)
  - XAI method categorization
  - SHAP global and local explanations
  - Counterfactual explanations
  - See `notebooks/solution.ipynb` and `app.py`

- **Task 4**: Knowledge Assessment (5%)
  - Concept-based vs counterfactual explanations
  - Interpretable complex models analysis

## 🛠️ Technologies Used

- **Machine Learning**: XGBoost, scikit-learn
- **Explainable AI**: SHAP, DiCE-ML
- **Visualization**: Matplotlib, Seaborn
- **Web Interface**: Gradio
- **Data Processing**: Pandas, NumPy
- **Development**: Jupyter Notebook, Python 3.12

## 📝 Usage Examples

### Running Predictions via Web App

1. Start the application: `python app.py`
2. Select a stakeholder role (Patient, Clinician, Engineer, or Governance/Auditor)
3. Enter patient data or load a random example
4. Click "Predict & Explain" to see:
   - Risk prediction
   - SHAP explanations (local and/or global)
   - Counterfactual recommendations
   - Performance metrics (for technical roles)

### Training New Models

1. Open `notebooks/solution.ipynb`
2. Run all cells to:
   - Load and preprocess data
   - Train and evaluate models
   - Generate XAI explanations
   - Save models to `models/` directory

## 🤝 Contributing

This is an academic project for WQF7009. For questions or issues, please refer to the course materials or contact the course instructor.

## 📄 License

This project is for academic purposes as part of the WQF7009 course.

## 🙏 Acknowledgments

- Heart Disease UCI Dataset
- SHAP library developers
- DiCE-ML library developers
- Gradio for the web interface framework

---

**Course**: WQF7009 Explainable Artificial Intelligence  
**Institution**: [Your University]  
**Academic Year**: 2025/2026 Semester 1
