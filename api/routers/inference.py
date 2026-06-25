import os
import torch
import torch.nn.functional as F
from fastapi import APIRouter, HTTPException

from api.models import InferenceRequest, InferenceResponse, JobStatus
from api.queue import FlowMLQueue
from worker.model_defs import get_model

router = APIRouter(
    prefix="/experiments",
    tags=["inference"]
)

queue = FlowMLQueue()

@router.post("/{experiment_id}/inference", response_model=InferenceResponse)
def run_inference(experiment_id: str, request: InferenceRequest):
    """
    Run prediction serving on user-provided input features using a completed experiment's trained model.
    """
    # 1. Validate input features size (MNIST/FashionMNIST/Synthetic uses 28x28 = 784 features)
    if len(request.data) != 784:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid feature size. Expected exactly 784 inputs (representing a 28x28 image), got {len(request.data)}."
        )

    # 2. Fetch experiment
    exp = queue.get_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment with ID {experiment_id} not found.")
        
    # 3. Check if completed
    if exp.status != JobStatus.COMPLETED:
        raise HTTPException(
            status_code=400, 
            detail=f"Inference requires the experiment to be completed. Current status: {exp.status}"
        )
        
    # 4. Locate model checkpoint
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    checkpoint_path = os.path.join(project_root, "artifacts", experiment_id, "model.pt")
    
    if not os.path.exists(checkpoint_path):
        raise HTTPException(
            status_code=404, 
            detail=f"Model checkpoint not found on disk at {checkpoint_path}. It might have been deleted."
        )

    try:
        # 5. Instantiate model and load checkpoint
        model = get_model(exp.spec.model_type)
        # Load weights on CPU for inference serving robustness
        state_dict = torch.load(checkpoint_path, map_location=torch.device('cpu'))
        model.load_state_dict(state_dict)
        model.eval()
        
        # 6. Run inference
        input_tensor = torch.tensor(request.data, dtype=torch.float32).unsqueeze(0)  # Shape: [1, 784]
        
        with torch.no_grad():
            logits = model(input_tensor)
            probs = F.softmax(logits, dim=1)
            prediction = torch.argmax(probs, dim=1).item()
            probabilities = probs.squeeze(0).tolist()
            
        return InferenceResponse(
            experiment_id=experiment_id,
            prediction=prediction,
            probabilities=probabilities
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference runtime error: {str(e)}"
        )
