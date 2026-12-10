
from pathlib import Path
import joblib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="AI Agent Failure Prediction API",
    description="Predicts AI agent failure categories using trained ML models",
    version="1.0.0"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

logistic_model = joblib.load(MODEL_DIR / "logistic_regression.pkl")
svm_model = joblib.load(MODEL_DIR / "linear_svm.pkl")

class PredictionInput(BaseModel):
    prompt: str
    context: str
    agent_answer: str
    domain: str
    difficulty: str

@app.get("/")
def home():
    return {"message": "AI Agent Failure Prediction API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: PredictionInput, model: str = "svm"):
    models = {
        "svm": svm_model,
        "logistic_regression": logistic_model
    }

    if model not in models:
        raise HTTPException(
            status_code=400,
            detail="Choose svm or logistic_regression"
        )

    model_text = (
        data.prompt + " " +
        data.context + " " +
        data.agent_answer
    )

    prediction_data = {
        "model_text": [model_text],
        "domain": [data.domain],
        "difficulty": [data.difficulty],
        "prompt_length": [len(data.prompt)],
        "context_length": [len(data.context)],
        "agent_answer_length": [len(data.agent_answer)]
    }

    prediction = models[model].predict(
        __import__("pandas").DataFrame(prediction_data)
    )

    return {
        "model_used": model,
        "predicted_failure_category": str(prediction[0])
    }
