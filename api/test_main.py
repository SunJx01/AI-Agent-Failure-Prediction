
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

sample_input = {
    "prompt": "Calculate the total price of 5 products",
    "context": "The agent must calculate the total using the supplied product prices.",
    "agent_answer": "I cannot calculate the total because I encountered an error.",
    "domain": "E-commerce",
    "difficulty": "Easy"
}

def test_home():
    response = client.get("/")
    assert response.status_code == 200

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_svm_prediction():
    response = client.post("/predict?model=svm", json=sample_input)
    assert response.status_code == 200
    assert response.json()["model_used"] == "svm"

def test_logistic_prediction():
    response = client.post(
        "/predict?model=logistic_regression",
        json=sample_input
    )
    assert response.status_code == 200
    assert response.json()["model_used"] == "logistic_regression"

def test_invalid_model():
    response = client.post("/predict?model=invalid", json=sample_input)
    assert response.status_code == 400
