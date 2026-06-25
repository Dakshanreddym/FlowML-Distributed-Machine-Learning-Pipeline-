import os
import shutil
import uuid
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query, BackgroundTasks

from api.models import ExperimentSpec, ExperimentResponse, JobStatus, MetricEntry
from api.queue import FlowMLQueue

router = APIRouter(
    prefix="/experiments",
    tags=["experiments"]
)

queue = FlowMLQueue()

@router.post("", response_model=ExperimentResponse, status_code=201)
def create_experiment(spec: ExperimentSpec):
    """
    Submit a new machine learning training job to the queue.
    """
    exp_id = str(uuid.uuid4())[:8]  # Short, readable ID
    try:
        response = queue.submit_experiment(exp_id, spec)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to submit experiment to Redis: {str(e)}")

@router.get("", response_model=List[ExperimentResponse])
def list_experiments(
    status: Optional[JobStatus] = Query(None, description="Filter experiments by status"),
    model_type: Optional[str] = Query(None, description="Filter by model type (cnn, mlp)"),
    sort_desc: bool = Query(True, description="Sort in descending order of creation time")
):
    """
    Retrieve all experiments, optionally filtered and sorted.
    """
    try:
        experiments = queue.list_experiments()
        
        # Apply filters
        if status:
            experiments = [e for e in experiments if e.status == status]
        if model_type:
            experiments = [e for e in experiments if e.spec.model_type.lower() == model_type.lower()]
            
        # Sorting
        experiments.sort(key=lambda x: x.created_at, reverse=sort_desc)
        return experiments
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to query experiments: {str(e)}")

@router.get("/{experiment_id}", response_model=ExperimentResponse)
def get_experiment(experiment_id: str):
    """
    Get current status and metrics summary for a specific experiment.
    """
    exp = queue.get_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment with ID {experiment_id} not found.")
    return exp

@router.get("/{experiment_id}/metrics", response_model=List[MetricEntry])
def get_experiment_metrics(experiment_id: str):
    """
    Retrieve the full metrics history (loss/accuracy curves) for a specific experiment.
    """
    exp = queue.get_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment with ID {experiment_id} not found.")
    return exp.metrics_history

def cleanup_local_artifacts(exp_id: str):
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    artifact_path = os.path.join(project_root, "artifacts", exp_id)
    if os.path.exists(artifact_path):
        try:
            shutil.rmtree(artifact_path)
            print(f"[-] Cleaned up local artifacts directory: {artifact_path}")
        except Exception as e:
            print(f"[!] Failed to delete artifacts dir {artifact_path}: {e}")

@router.delete("/{experiment_id}")
def delete_experiment(experiment_id: str, background_tasks: BackgroundTasks):
    """
    Cancel a running job (from queue) or delete all stored metadata and checkpoints.
    """
    exp = queue.get_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment with ID {experiment_id} not found.")
    
    deleted = queue.delete_experiment(experiment_id)
    if not deleted:
        raise HTTPException(status_code=500, detail="Failed to delete experiment from Redis.")
        
    # Queue cleanup of local model checkpoints on disk
    background_tasks.add_task(cleanup_local_artifacts, experiment_id)
    
    return {"message": f"Experiment {experiment_id} deleted successfully."}
