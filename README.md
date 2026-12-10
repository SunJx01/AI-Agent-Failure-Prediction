Readme was polished via AI for better understanding

# AI Agent Failure Prediction

An end-to-end machine learning project that predicts potential AI agent failure categories using text and structured input features. The project demonstrates machine learning development, experiment tracking, model testing, containerisation, CI automation, cloud deployment, monitoring and governance.

## 1. Project Overview

This project uses the AI Agent Failure Benchmark dataset developed for the coursework.

Two machine learning models are implemented and compared:

- Logistic Regression
- Linear Support Vector Machine (Linear SVM)

The models use TF-IDF text features alongside categorical and numerical features to predict one of 12 failure categories.

**Important:** The dataset is synthetic. Reported evaluation results should not be interpreted as evidence of equivalent performance on real-world AI agent failures.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| API | FastAPI |
| Machine learning | Scikit-learn |
| Experiment tracking | MLflow |
| Data processing | Pandas, NumPy |
| Model persistence | Joblib |
| Testing | Pytest |
| Containerisation | Docker, Docker Compose |
| CI and image publishing | GitHub Actions, GitHub Container Registry |
| Cloud deployment | Microsoft Azure Container Apps |
| Monitoring | Statistical data drift detection using KS test |

## 3. Repository Structure

```text
AI-Agent-Failure-Prediction/
├── api/
│   ├── main.py
│   ├── test_main.py
│   ├── requirements.txt
│   └── Dockerfile
├── models/
│   ├── logistic_regression.pkl
│   └── linear_svm.pkl
├── notebooks/
│   └── model_training.ipynb
├── tests/
│   └── regression_testing.py
├── .github/
│   └── workflows/
│       └── ci.yml
├── docker-compose.yml
├── .gitignore
└── README.md
```

## 4. Dataset Management

The dataset is managed separately from the GitHub repository to avoid committing large data files.

### Google Drive – CW1 Dataset

Store the following files in your Google Drive coursework folder:

```text
MyDrive/
└── CW1/
    └── AI-Agent-Failure-Prediction/
        ├── raw/
        │   └── original_dataset.csv
        └── interim/
            └── intermediate_dataset.csv
```

The original and intermediate datasets are retained in Google Drive and accessed by mounting Google Drive in Google Colab.

### Processed Dataset – Local PC

The processed dataset is stored locally and excluded from Git:

```text
AI-Agent-Failure-Prediction/
└── data/
    └── processed/
        └── processed_dataset.csv
```

The actual filenames and paths should be updated to match the files used in the coursework.

**Note:** Colab cannot directly access a dataset stored only on a local PC. Upload the processed dataset to the Colab session when required, or temporarily copy it to Google Drive.

### Mounting Google Drive in Google Colab

```python
from google.colab import drive
drive.mount('/content/drive')
```

Example paths:

```python
raw_data_path = (
    "/content/drive/MyDrive/CW1/"
    "AI-Agent-Failure-Prediction/raw/original_dataset.csv"
)

interim_data_path = (
    "/content/drive/MyDrive/CW1/"
    "AI-Agent-Failure-Prediction/interim/intermediate_dataset.csv"
)
```

## 5. Local Installation

### Prerequisites

- Python 3.13
- Git
- Docker Desktop (for container execution)

Clone the repository:

```bash
git clone https://github.com/SunJx01/AI-Agent-Failure-Prediction.git
cd AI-Agent-Failure-Prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install API dependencies:

```bash
pip install -r api/requirements.txt
```

## 6. Running the API

Start the FastAPI application:

```bash
uvicorn api.main:app --reload --port 8000
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

Available endpoints:

| Endpoint | Purpose |
|---|---|
| `/` | API information |
| `/health` | Health check |
| `/predict?model=svm` | Linear SVM prediction |
| `/predict?model=logistic_regression` | Logistic Regression prediction |

## 7. Running Tests

Run the API tests:

```bash
pytest -v
```

The test suite validates the API functionality.

Regression testing also evaluates model predictions against the defined performance threshold. The current evaluation uses a minimum macro F1 threshold of 0.90.

## 8. Docker Execution

Build and start the application:

```bash
docker compose up --build
```

Stop the containers:

```bash
docker compose down
```

The API is exposed on port 8000.

## 9. Machine Learning and Experiment Tracking

The project compares Logistic Regression and Linear SVM using a stratified 80/20 train-test split.

The pipeline includes:

- Text feature extraction using TF-IDF.
- Categorical feature encoding.
- Numerical feature preprocessing.
- Model training and evaluation.
- Experiment tracking using MLflow.
- Model persistence using Joblib.

Evaluation metrics include accuracy, macro precision, macro recall and macro F1-score.

## 10. CI and Cloud Deployment

GitHub Actions automates testing and Docker image publishing.

The container image is published to GitHub Container Registry:

```text
ghcr.io/sunjx01/ai-agent-failure-prediction:latest
```

The API is deployed using Azure Container Apps.

Live API documentation:

https://ai-agent-api.politesea-9c359552.italynorth.azurecontainerapps.io/docs

## 11. Monitoring and Governance

The project demonstrates:

- Statistical data drift detection using the Kolmogorov-Smirnov test.
- A threshold-based model regression evaluation.
- A retraining review decision when drift is detected.
- Dataset and model governance metadata.

The drift experiment uses deliberately modified test data. It demonstrates a monitoring approach rather than continuous monitoring of live production traffic. Retraining is a review decision, not an automatically executed retraining pipeline.

## 12. Limitations

- The benchmark dataset is synthetic.
- The dataset contains template and wording patterns that may influence evaluation performance.
- Perfect test metrics do not establish real-world generalisation.
- Drift detection is demonstrated using simulated incoming data.
- Model retraining is not automatically triggered.
- GitHub Actions automates testing and image publishing; Azure deployment is performed separately.

## 13. Reproducibility and Data Protection

- Dataset files are maintained outside GitHub.
- Local environment files and credentials must never be committed.
- Trained model artefacts are stored in the repository for API deployment.
- Dataset paths should be configured according to the local environment.
- Python dependencies should be installed using the supplied requirements file.

## 14. Academic Context

This repository supports the COM774 coursework on scalable intelligence engineering and MLOps.

All external sources, datasets, libraries and code should be appropriately acknowledged in the submitted academic work.