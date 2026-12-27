# 🏠 House Price Prediction using Machine Learning

A Machine Learning project that predicts house prices using the Kaggle House Prices dataset. The project includes data analysis, preprocessing, model training, and a Flask-based web application.

## 🚀 Project Overview

This project uses Machine Learning to estimate house prices based on property features such as overall quality, living area, garage capacity, and other housing characteristics.

## 🛠️ Technologies Used

- Python and Flask for the local web application
- Flask-WTF for CSRF protection and Werkzeug for request utilities
- SQLite for local prediction history
- NumPy, pandas, SciPy, and scikit-learn for data processing and machine learning
- Matplotlib and SHAP for model explanations; Seaborn for optional EDA
- Gradient Boosting pipeline with feature engineering and preprocessing
- HTML and CSS for the web interface
- XGBoost is an optional model-comparison dependency and is not required by the app

## 📊 Project Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Missing Value Handling
5. Feature Preprocessing
6. Model Training
7. Model Evaluation
8. House Price Prediction
9. Flask Web Application with SHAP explanations
10. Kaggle Submission

## 🤖 Machine Learning Model

- Website model: saved Gradient Boosting pipeline at
  `advanced_ml/house_price_model_advanced.pkl`
- Training Dataset: 1460 records
- Testing Dataset: 1459 records
- Preprocessing: feature engineering, imputation, and One-Hot Encoding inside the saved pipeline
- SHAP explains each website prediction using that same pipeline; explanations describe model contributions, not causes.

The website model (`.pkl`) and Kaggle `data/train.csv` are not included in
GitHub. Obtain both separately from sources you trust and place them at the
paths above and `data/train.csv`, respectively. The app loads the model and
training CSV during startup. Pickle files can execute code when loaded; do not
use an artifact unless you trust its source. The repository does not provide a
model download URL.

## Separate Training and Submission Workflows

The old `advanced_ml.final_model` entry point is deprecated. It remains in the
repository for backwards-compatible imports, but running it stops with a
message; it no longer trains a model or creates a submission.

`requirements.txt` contains the pinned Flask runtime and scientific packages.
`requirements-training.txt` includes it and adds Seaborn for optional EDA.
XGBoost is optional and is not pinned. The pins reproduce the inspected
environment, not necessarily the environment used to create the existing
model. Compatibility of that model with these versions has not been verified;
test it separately before claiming support.

Training reads `data/train.csv`. After obtaining the Kaggle training CSV from a
trusted source, place it at that path and supply a new explicit version:

```bash
python -m advanced_ml.train_model --version v1
```

Selected estimator parameters and the random seed are stored in
`advanced_ml/training_config.json`; keep this configuration under version
control with the workflow. Training writes a versioned model and its
JSON manifest under `advanced_ml/artifacts/`, for example
`house_price_gb_v1.pkl` and `house_price_gb_v1.pkl.json`. The manifest records
the library versions, selected parameters, training row count, target column,
and SHA-256 checksums for the exact training CSV bytes and model artifact.
Model and manifest files are created exclusively; a version already in use is
never overwritten. Training does not read test data or generate a submission.

Submission generation is a separate explicit command. It requires a trusted
model artifact, `data/test.csv`, and a new output path. Missing output
directories are created when the command is explicitly run:

```bash
python -m advanced_ml.generate_submission \
  --model advanced_ml/artifacts/house_price_gb_v1.pkl \
  --test-data data/test.csv \
  --output submissions/submission_v1.csv
```

The submission command checks its paths and input columns before loading the
model, preserves input IDs and row order, validates one finite prediction per
row, and refuses to overwrite an existing output. Pickle model files can
execute code when loaded; use only artifacts from a trusted source.

The Flask website continues to use its existing
`advanced_ml/house_price_model_advanced.pkl` path. Creating a versioned model
does not switch the website to it. Do not rename or substitute an artifact
unless its compatibility with the web app has been verified.

## 🏆 Kaggle Competition Result

- Competition: House Prices - Advanced Regression Techniques
- Public Score: **0.14737**
- Evaluation Metric: RMSLE

## 💻 Windows Setup and Local Use

### 1. Clone the repository and create a virtual environment

Run these commands in PowerShell:

```powershell
git clone https://github.com/vaishnavibinorkar/House-Price-Prediction.git
Set-Location House-Price-Prediction
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

The requirements pins have compatible wheels for Python 3.14.5 on Windows
x64. This does not verify that the existing model artifact can be loaded by
those versions.

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For training and optional EDA, install the extended set instead:

```powershell
python -m pip install -r requirements-training.txt
```

### 3. Provide the local model and training data

Obtain the trusted model artifact and Kaggle `train.csv` separately; neither
is included in GitHub. Place them at:

- `advanced_ml/house_price_model_advanced.pkl`
- `data/train.csv`

The app requires both at startup. These files are ignored by Git and should
not be committed.

### 4. Set the Flask secret key and start the app

Generate a fresh secret in the current PowerShell session, then run the
application:

```powershell
$env:FLASK_SECRET_KEY = python -c "import secrets; print(secrets.token_hex(32))"
python appp.py
```

Open your browser and visit:

http://127.0.0.1:5000/

The environment variable is temporary to that PowerShell session. Never put
the generated value in source control or share it.

## Tests

The project tests use Python's built-in `unittest`; pytest is not required.
The app-related tests import the Flask application, so first provide the
trusted model artifact and `data/train.csv` as described above. Then run:

```powershell
python -m unittest discover -s tests -v
```

## Prediction History

Successful single-house predictions and two-house comparisons are saved locally
in `instance/prediction_history.db`. The database stores the prediction time in
UTC, predicted prices, and only the 18 values submitted for each house. It does
not store SHAP images, IP addresses, or the model's completed feature row.
History details show the saved result and inputs; they do not rerun the model.

This app has no accounts, so its history is shared with anyone who can access
the running local app. Do not expose it as a multi-user service without adding
authentication and user-specific history.

The app uses Flask-WTF to protect all POST forms, including prediction and
history deletion.

## 📁 Project Structure

```text
House-Price-Prediction/
├── advanced_ml/
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── final_model.py                 # Deprecated compatibility entry point
│   ├── generate_submission.py
│   ├── model_comparison.py
│   ├── model_tuning.py
│   ├── overfitting_analysis.py
│   ├── preprocessing.py
│   ├── train_model.py
│   └── training_config.json
├── explainable_ai/
│   ├── prediction_explanation.py
│   ├── shap_analysis.py
│   └── web_explanations.py
├── screenshots/
├── static/
│   ├── comparison.css
│   ├── history.css
│   └── style.css
├── templates/
│   ├── compare.html
│   ├── comparison_result.html
│   ├── history.html
│   ├── history_detail.html
│   ├── index.html
│   └── result.html
├── tests/
│   ├── test_house_comparison.py
│   ├── test_model_workflows.py
│   └── test_prediction_history.py
├── data/                              # Local Kaggle CSVs; not committed
├── instance/                          # Local SQLite history; not committed
├── appp.py
├── history_store.py
├── main.py
├── predict.py
├── submission.py
├── train_final.py
├── requirements.txt
├── requirements-training.txt
├── README.md
└── .gitignore
```

Model artifacts, Kaggle CSVs, local databases, virtual environments, caches,
generated outputs, and backup files are excluded from this structure and
should remain out of GitHub.

## Deployment Scope

This project is configured for local use. Running `python appp.py` starts
Flask's development server with debug mode enabled; do not expose it publicly.
Public deployment requires additional configuration, including a production
WSGI server, debug disabled, secure secret management, trusted provisioning of
the model and training data, persistent database storage, and authentication
and user-specific history. These production controls are not configured here.

## 🌐 Website Preview

### Home Page
![Home Page](screenshots/home.png.png)

### Prediction Result
![Prediction Result](screenshots/result.png)

## 📚 What I Learned

- Practical Data Analysis
- Data Preprocessing
- Machine Learning Model Training
- Model Evaluation
- Flask Web Development
- Kaggle Competition Workflow
- Git and GitHub

## 👩‍💻 Author

**Vaishnavi Vijay Binorkar**

B.Tech Student | Artificial Intelligence & Data Science

Interested in Artificial Intelligence, Machine Learning, and AI Engineering.

---

⭐ Thank you for visiting my project!s