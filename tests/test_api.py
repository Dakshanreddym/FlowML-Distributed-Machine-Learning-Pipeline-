import os
import sys
import pytest
from datetime import datetime
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app
from api.models import ExperimentResponse, ExperimentSpec, JobStatus, MetricEntry

client = TestClient(app)

# Helper to create stub ExperimentResponse
def get_stub_experiment(exp_id="test-exp-1", status=JobStatus.QUEUED, progress=0.0):
    spec = ExperimentSpec(
        model_type="cnn",
        dataset_type="synthetic",
        hyperparams={"epochs": 3, "batch_size": 64, "learning_rate": 0.001},
        workers=2,
        distributed=True
    )
    return ExperimentResponse(
        id=exp_id,
        spec=spec,
        status=status,
        created_at=datetime.utcnow(),
        progress=progress,
        metrics_history=[]
    )

def test_health_check_healthy():
    with patch("api.main.queue.ping", return_value=True), \
         patch("api.main.queue.get_worker_count", return_value=2):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["redis_connected"] is True
        assert data["estimated_workers"] == 2

def test_health_check_unhealthy():
    with patch("api.main.queue.ping", return_value=False):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "unhealthy"
        assert data["redis_connected"] is False

def test_create_experiment():
    stub = get_stub_experiment("test-id-123")
    
    with patch("api.routers.experiments.queue.submit_experiment", return_value=stub):
        payload = {
            "model_type": "cnn",
            "dataset_type": "synthetic",
            "hyperparams": {
                "epochs": 3,
                "batch_size": 64,
                "learning_rate": 0.001
            },
            "workers": 2,
            "distributed": True
        }
        response = client.post("/experiments", json=payload)
        assert response.status_code == 201
        data = response.json()
        assert data["id"] == "test-id-123"
        assert data["status"] == "queued"
        assert data["spec"]["model_type"] == "cnn"

def test_list_experiments():
    stub1 = get_stub_experiment("exp-1")
    stub2 = get_stub_experiment("exp-2", status=JobStatus.RUNNING, progress=50.0)
    
    with patch("api.routers.experiments.queue.list_experiments", return_value=[stub1, stub2]):
        response = client.get("/experiments")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert data[0]["id"] == "exp-1"
        assert data[1]["id"] == "exp-2"
        assert data[1]["status"] == "running"

def test_get_experiment_details_not_found():
    with patch("api.routers.experiments.queue.get_experiment", return_value=None):
        response = client.get("/experiments/non-existent-id")
        assert response.status_code == 404
        assert response.json()["detail"] == "Experiment with ID non-existent-id not found."

def test_get_experiment_details_found():
    stub = get_stub_experiment("exp-found")
    with patch("api.routers.experiments.queue.get_experiment", return_value=stub):
        response = client.get("/experiments/exp-found")
        assert response.status_code == 200
        assert response.json()["id"] == "exp-found"

def test_delete_experiment():
    stub = get_stub_experiment("exp-delete")
    with patch("api.routers.experiments.queue.get_experiment", return_value=stub), \
         patch("api.routers.experiments.queue.delete_experiment", return_value=True), \
         patch("api.routers.experiments.cleanup_local_artifacts") as mock_cleanup:
        response = client.delete("/experiments/exp-delete")
        assert response.status_code == 200
        assert response.json()["message"] == "Experiment exp-delete deleted successfully."

def test_inference_not_completed():
    stub = get_stub_experiment("exp-inf-queued", status=JobStatus.QUEUED)
    with patch("api.routers.inference.queue.get_experiment", return_value=stub):
        payload = {"data": [0.0] * 784}
        response = client.post("/experiments/exp-inf-queued/inference", json=payload)
        assert response.status_code == 400
        assert "inference requires the experiment to be completed" in response.json()["detail"].lower()

def test_inference_invalid_size():
    stub = get_stub_experiment("exp-inf-size", status=JobStatus.COMPLETED)
    with patch("api.routers.inference.queue.get_experiment", return_value=stub):
        # Only 10 inputs instead of 784
        payload = {"data": [0.0] * 10}
        response = client.post("/experiments/exp-inf-size/inference", json=payload)
        assert response.status_code == 400
        assert "invalid feature size" in response.json()["detail"].lower()
