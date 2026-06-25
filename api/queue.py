import os
import json
import redis
from typing import List, Optional, Dict, Any
from datetime import datetime
from api.models import ExperimentResponse, ExperimentSpec, JobStatus, MetricEntry

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))

class FlowMLQueue:
    def __init__(self):
        self.client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            decode_responses=True,
            socket_timeout=0.5,
            socket_connect_timeout=0.5
        )
        self.queue_key = "flowml:queue"
        self.experiment_prefix = "flowml:experiment"
        self.metrics_prefix = "flowml:metrics"

    def ping(self) -> bool:
        try:
            return self.client.ping()
        except Exception:
            return False

    def get_worker_count(self) -> int:
        try:
            info = self.client.info("clients")
            return int(info.get("connected_clients", 1))
        except Exception:
            return 0

    def submit_experiment(self, exp_id: str, spec: ExperimentSpec) -> ExperimentResponse:
        now = datetime.utcnow()
        response = ExperimentResponse(
            id=exp_id,
            spec=spec,
            status=JobStatus.QUEUED,
            created_at=now,
            progress=0.0,
            metrics_history=[]
        )
        
        # Save experiment state
        self.save_experiment(response)
        
        # Enqueue experiment
        try:
            self.client.rpush(self.queue_key, exp_id)
        except Exception as e:
            print(f"[Queue Warning] Failed to push to Redis queue: {e}")
        return response

    def save_experiment(self, exp: ExperimentResponse):
        key = f"{self.experiment_prefix}:{exp.id}"
        try:
            self.client.set(key, exp.model_dump_json())
        except Exception as e:
            print(f"[Queue Warning] Failed to save experiment: {e}")

    def get_experiment(self, exp_id: str) -> Optional[ExperimentResponse]:
        key = f"{self.experiment_prefix}:{exp_id}"
        try:
            data = self.client.get(key)
            if not data:
                return None
            
            exp_dict = json.loads(data)
            # Hydrate metrics history from the metrics list
            metrics_key = f"{self.metrics_prefix}:{exp_id}"
            metrics_data = self.client.lrange(metrics_key, 0, -1)
            metrics_history = []
            for m_str in metrics_data:
                try:
                    m_dict = json.loads(m_str)
                    metrics_history.append(MetricEntry(**m_dict))
                except Exception:
                    pass
            
            exp_dict["metrics_history"] = metrics_history
            return ExperimentResponse(**exp_dict)
        except Exception as e:
            print(f"[Queue Warning] Failed to retrieve experiment: {e}")
            # If Redis is offline, we can construct a stub response for local runtime
            return None

    def list_experiments(self) -> List[ExperimentResponse]:
        try:
            keys = self.client.keys(f"{self.experiment_prefix}:*")
            experiments = []
            for key in keys:
                exp_id = key.split(":")[-1]
                exp = self.get_experiment(exp_id)
                if exp:
                    experiments.append(exp)
            return sorted(experiments, key=lambda x: x.created_at, reverse=True)
        except Exception as e:
            print(f"[Queue Warning] Failed to list experiments: {e}")
            return []

    def add_metric(self, exp_id: str, epoch: int, step: int, loss: float, accuracy: float):
        metrics_key = f"{self.metrics_prefix}:{exp_id}"
        entry = MetricEntry(
            epoch=epoch,
            step=step,
            loss=loss,
            accuracy=accuracy,
            timestamp=datetime.utcnow().timestamp()
        )
        try:
            self.client.rpush(metrics_key, entry.model_dump_json())
        except Exception as e:
            print(f"[Queue Warning] Failed to add metric to Redis: {e}")
            
        # Update progress and status if needed in the main experiment document
        exp = self.get_experiment(exp_id)
        if exp and exp.status == JobStatus.RUNNING:
            total_epochs = exp.spec.hyperparams.epochs
            progress = min(100.0, round(((epoch - 1) + (1.0 if total_epochs == 1 else 0.5)) / total_epochs * 100.0, 1))
            if epoch == total_epochs:
                progress = 100.0
            exp.progress = progress
            self.save_experiment(exp)

    def update_status(self, exp_id: str, status: JobStatus, error_message: Optional[str] = None, checkpoint_path: Optional[str] = None):
        exp = self.get_experiment(exp_id)
        if exp:
            exp.status = status
            now = datetime.utcnow()
            if status == JobStatus.RUNNING:
                exp.started_at = now
            elif status in [JobStatus.COMPLETED, JobStatus.FAILED]:
                exp.completed_at = now
                if status == JobStatus.COMPLETED:
                    exp.progress = 100.0
            
            if error_message:
                exp.error_message = error_message
            if checkpoint_path:
                exp.checkpoint_path = checkpoint_path
            
            self.save_experiment(exp)

    def dequeue_experiment(self, timeout: int = 5) -> Optional[str]:
        try:
            result = self.client.blpop(self.queue_key, timeout=timeout)
            if result:
                return result[1]
        except Exception as e:
            print(f"[Queue Warning] Failed to dequeue experiment: {e}")
            time.sleep(timeout)
        return None

    def delete_experiment(self, exp_id: str) -> bool:
        key = f"{self.experiment_prefix}:{exp_id}"
        metrics_key = f"{self.metrics_prefix}:{exp_id}"
        try:
            exists = self.client.exists(key)
            if not exists:
                return False
                
            self.client.delete(key)
            self.client.delete(metrics_key)
            self.client.lrem(self.queue_key, 0, exp_id)
            return True
        except Exception as e:
            print(f"[Queue Warning] Failed to delete experiment: {e}")
            return False
