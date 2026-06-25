from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime

class ModelType(str, Enum):
    CNN = "cnn"
    MLP = "mlp"

class DatasetType(str, Enum):
    MNIST = "MNIST"
    FASHION_MNIST = "FashionMNIST"
    SYNTHETIC = "synthetic"

class Hyperparameters(BaseModel):
    epochs: int = Field(default=3, ge=1, description="Number of training epochs")
    batch_size: int = Field(default=64, ge=1, description="Batch size for training")
    learning_rate: float = Field(default=0.001, gt=0, description="Learning rate")

class ExperimentSpec(BaseModel):
    model_type: ModelType = Field(default=ModelType.CNN, description="Model architecture type")
    dataset_type: DatasetType = Field(default=DatasetType.MNIST, description="Dataset name")
    hyperparams: Hyperparameters = Field(default_factory=Hyperparameters)
    workers: int = Field(default=2, ge=1, le=8, description="Number of DDP processes to spawn")
    distributed: bool = Field(default=True, description="Whether to run in distributed (DDP) mode")

class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

class MetricEntry(BaseModel):
    epoch: int
    step: int
    loss: float
    accuracy: float
    timestamp: float

class ExperimentResponse(BaseModel):
    id: str
    spec: ExperimentSpec
    status: JobStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress: float = 0.0  # Percentage 0.0 to 100.0
    metrics_history: List[MetricEntry] = []
    error_message: Optional[str] = None
    checkpoint_path: Optional[str] = None

class InferenceRequest(BaseModel):
    # Expecting a representation of input data (e.g. 784 values for 28x28 images or list of list of floats for batches)
    data: List[float] = Field(..., description="Flattened float list of input features (e.g. 784 elements for a 28x28 image)")

class InferenceResponse(BaseModel):
    experiment_id: str
    prediction: int
    probabilities: List[float]
