import os
import sys
import json
import subprocess
import tempfile
import time
import random
import traceback
import signal

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.queue import FlowMLQueue
from api.models import JobStatus

# Global flag for graceful termination
running = True

def handle_sigterm(signum, frame):
    global running
    print("Received termination signal. Worker shutting down gracefully after current job...")
    running = False

signal.signal(signal.SIGTERM, handle_sigterm)
signal.signal(signal.SIGINT, handle_sigterm)

def main():
    print("FlowML Worker started. Polling for jobs...")
    queue = FlowMLQueue()

    # Pre-warm/ensure dataset folder is accessible
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    artifacts_dir = os.path.join(project_root, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    while running:
        try:
            # Poll for a job
            exp_id = queue.dequeue_experiment(timeout=2)
            if not exp_id:
                continue

            print(f"[*] Worker retrieved job: {exp_id}")
            exp = queue.get_experiment(exp_id)
            if not exp:
                print(f"[!] Experiment details not found for ID: {exp_id}. Skipping.")
                continue

            # Update status to RUNNING
            queue.update_status(exp_id, JobStatus.RUNNING)
            spec = exp.spec

            # 1. Download/Cache dataset beforehand to avoid concurrent download race conditions
            print(f"[*] Pre-checking dataset: {spec.dataset_type}...")
            try:
                from worker.dataset import download_only_dataset
                download_only_dataset(spec.dataset_type)
            except Exception as e:
                print(f"[!] Error downloading dataset: {e}")
                queue.update_status(exp_id, JobStatus.FAILED, error_message=f"Failed to prepare dataset: {str(e)}")
                continue

            # 2. Write spec to a temp file for the trainer subprocess to read
            fd, spec_path = tempfile.mkstemp(suffix=".json", prefix=f"spec_{exp_id}_")
            try:
                with os.fdopen(fd, 'w') as tmp:
                    tmp.write(spec.model_dump_json())

                # 3. Formulate launch command
                is_gpu = torch_cuda_available()
                use_ddp = spec.distributed and spec.workers > 1
                
                # Check for command line paths
                worker_dir = os.path.join(project_root, "worker")
                
                if use_ddp:
                    num_workers = spec.workers
                    # Select a random port in case multiple DDP runners start on the same host
                    master_port = random.randint(20000, 29000)
                    cmd = [
                        "torchrun",
                        f"--nproc_per_node={num_workers}",
                        f"--master_port={master_port}",
                        os.path.join(worker_dir, "ddp_trainer.py"),
                        "--experiment-id", exp_id,
                        "--spec-path", spec_path
                    ]
                else:
                    cmd = [
                        sys.executable,
                        os.path.join(worker_dir, "single_trainer.py"),
                        "--experiment-id", exp_id,
                        "--spec-path", spec_path
                    ]

                print(f"[*] Launching training command: {' '.join(cmd)}")
                
                # Run the subprocess
                start_time = time.time()
                # Run training and log to console
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    cwd=project_root
                )

                # Stream logs to stdout
                while True:
                    line = process.stdout.readline()
                    if not line and process.poll() is not None:
                        break
                    if line:
                        print(f"[TRAIN {exp_id}] {line.strip()}", flush=True)

                process.wait()
                exit_code = process.returncode
                duration = time.time() - start_time

                if exit_code == 0:
                    checkpoint_file = os.path.join(artifacts_dir, exp_id, "model.pt")
                    print(f"[+] Experiment {exp_id} completed successfully in {duration:.2f}s.")
                    queue.update_status(
                        exp_id, 
                        JobStatus.COMPLETED, 
                        checkpoint_path=checkpoint_file
                    )
                else:
                    print(f"[!] Experiment {exp_id} failed with exit code: {exit_code}")
                    queue.update_status(
                        exp_id, 
                        JobStatus.FAILED, 
                        error_message=f"Training process exited with non-zero code: {exit_code}"
                    )

            except Exception as e:
                traceback.print_exc()
                queue.update_status(exp_id, JobStatus.FAILED, error_message=f"Worker exception: {str(e)}")
            finally:
                # Clean up temp file
                if os.path.exists(spec_path):
                    try:
                        os.remove(spec_path)
                    except OSError:
                        pass
        except Exception as e:
            print(f"[!] General worker error: {e}")
            traceback.print_exc()
            time.sleep(2)

def torch_cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False

if __name__ == "__main__":
    main()
