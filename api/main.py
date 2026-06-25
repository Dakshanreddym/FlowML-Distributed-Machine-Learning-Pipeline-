import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routers import experiments, inference
from api.queue import FlowMLQueue

app = FastAPI(
    title="FlowML",
    description="Orchestration Platform for Submitting, Monitoring, and Serving ML Experiments",
    version="1.0.0"
)

# Enable CORS for external dashboards / client web applications
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Connect Routers
app.include_router(experiments.router)
app.include_router(inference.router)

queue = FlowMLQueue()

@app.get("/health")
def health_check():
    """
    Check API service health and check Redis connectivity.
    """
    redis_ok = queue.ping()
    if redis_ok:
        worker_estimate = queue.get_worker_count()
        return {
            "status": "healthy",
            "redis_connected": True,
            "estimated_workers": worker_estimate
        }
    else:
        return {
            "status": "unhealthy",
            "redis_connected": False,
            "detail": "Failed to connect to Redis server."
        }

@app.get("/")
def read_root():
    return {
        "message": "Welcome to FlowML REST API Gateway. Visit /docs for OpenAPI specifications."
    }
