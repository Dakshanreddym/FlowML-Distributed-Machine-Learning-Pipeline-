import os
os.environ["USE_LIBUV"] = "0"
import sys
import json
import time
import subprocess
import tempfile
import psutil

def check_redis():
    try:
        import redis
        r = redis.Redis(host='localhost', port=6379, socket_timeout=1)
        return r.ping()
    except Exception:
        return False

def get_cpu_utilization():
    return psutil.cpu_percent(interval=None)

def main():
    print("=" * 60)
    print("FlowML: Performance Benchmarking Runner")
    print("=" * 60)
    
    redis_online = check_redis()
    print(f"Redis Status: {'ONLINE' if redis_online else 'OFFLINE (Proceeding with warning)'}")
    
    # Define a small CNN model spec on Synthetic dataset for benchmarking
    spec_data = {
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
    
    # Create temp spec file
    fd, spec_path = tempfile.mkstemp(suffix=".json", prefix="benchmark_spec_")
    try:
        with os.fdopen(fd, 'w') as tmp:
            tmp.write(json.dumps(spec_data))
            
        project_root = os.path.dirname(os.path.abspath(__file__))
        worker_dir = os.path.join(project_root, "worker")
        
        # 1. Benchmark Single Process
        print("\n[*] Starting Single-Process Baseline Training...")
        single_cmd = [
            sys.executable,
            os.path.join(worker_dir, "single_trainer.py"),
            "--experiment-id", "bench_single",
            "--spec-path", spec_path
        ]
        
        # Start CPU measuring
        psutil.cpu_percent(interval=None) # Reset cpu counter
        start_cpu = get_cpu_utilization()
        
        t0 = time.time()
        p_single = subprocess.Popen(single_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=project_root)
        
        # Poll cpu usage during run
        cpu_usages = []
        while p_single.poll() is None:
            cpu_usages.append(get_cpu_utilization())
            time.sleep(0.5)
            
        p_single.wait()
        t1 = time.time()
        
        single_time = t1 - t0
        avg_single_cpu = sum(cpu_usages) / max(1, len(cpu_usages))
        print(f"[+] Single-Process completed in {single_time:.2f} seconds (Avg CPU: {avg_single_cpu:.1f}%)")
        
        if p_single.returncode != 0:
            print(f"[!] Single-process training failed with exit code {p_single.returncode}.")
            return

        # 2. Benchmark DDP (2 simulated CPU processes)
        print("\n[*] Starting DDP Distributed Training (2 processes)...")
        ddp_cmd = [
            "torchrun",
            "--nproc_per_node=2",
            os.path.join(worker_dir, "ddp_trainer.py"),
            "--experiment-id", "bench_ddp",
            "--spec-path", spec_path
        ]
        
        psutil.cpu_percent(interval=None) # Reset cpu counter
        t0 = time.time()
        p_ddp = subprocess.Popen(ddp_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=project_root)
        
        ddp_cpu_usages = []
        while p_ddp.poll() is None:
            ddp_cpu_usages.append(get_cpu_utilization())
            time.sleep(0.5)
            
        p_ddp.wait()
        t1 = time.time()
        
        ddp_time = t1 - t0
        avg_ddp_cpu = sum(ddp_cpu_usages) / max(1, len(ddp_cpu_usages))
        print(f"[+] DDP (2 processes) completed in {ddp_time:.2f} seconds (Avg CPU: {avg_ddp_cpu:.1f}%)")
        
        if p_ddp.returncode != 0:
            print(f"[!] DDP training failed with exit code {p_ddp.returncode}.")
            return
            
        # 3. Print Results
        speedup = single_time / ddp_time
        device_name = "CUDA (GPU)" if torch_cuda_available() else "CPU only"
        
        table = f"""
## Benchmark Results

| Metric | Single-Process Baseline | DDP Distributed (2 workers) |
|---|---|---|
| **Model** | CNN | CNN |
| **Dataset** | Synthetic (2000 samples) | Synthetic (2000 samples) |
| **Epochs** | 3 | 3 |
| **Execution Device** | {device_name} | {device_name} |
| **Wall-Clock Time** | {single_time:.2f}s | {ddp_time:.2f}s |
| **Speedup Ratio** | 1.00x (Baseline) | **{speedup:.2f}x** |
| **Avg CPU Utilization** | {avg_single_cpu:.1f}% | {avg_ddp_cpu:.1f}% |
"""
        print("\n" + "=" * 60)
        print("BENCHMARK PERFORMANCE SUMMARY")
        print("=" * 60)
        print(table)
        print("=" * 60)
        
        # Save results to a file for inclusion in README
        results_file = os.path.join(project_root, "benchmark_results.md")
        with open(results_file, "w") as f:
            f.write(table)
        print(f"Results successfully saved to {results_file}")

    finally:
        if os.path.exists(spec_path):
            try:
                os.remove(spec_path)
            except OSError:
                pass

def torch_cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False

if __name__ == "__main__":
    main()
