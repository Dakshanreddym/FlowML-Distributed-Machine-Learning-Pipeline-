import os
os.environ["USE_LIBUV"] = "0"
import sys
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# Add project root to path to allow absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worker.model_defs import get_model
from worker.dataset import get_dataset
from api.queue import FlowMLQueue
from api.models import ExperimentSpec

def setup_ddp():
    # Environment variables are set automatically by torchrun
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    
    # Configure backend: Windows only supports gloo for DDP
    if sys.platform == "win32":
        backend = "gloo"
    else:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    
    if "MASTER_ADDR" not in os.environ:
        os.environ["MASTER_ADDR"] = "localhost"
    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_PORT"] = "12355"

    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size
    )
    return rank, world_size, local_rank

def cleanup_ddp():
    dist.destroy_process_group()

def average_tensor(val, device):
    """
    Utility to average a metric tensor across all processes.
    """
    tensor = torch.tensor(val, dtype=torch.float32, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= dist.get_world_size()
    return tensor.item()

def sum_tensor(val, device):
    """
    Utility to sum a metric tensor across all processes.
    """
    tensor = torch.tensor(val, dtype=torch.float32, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", type=str, required=True, help="Experiment ID")
    parser.add_argument("--spec-path", type=str, required=True, help="Path to JSON file containing spec")
    args = parser.parse_args()

    # DDP Initialization
    rank, world_size, local_rank = setup_ddp()
    
    # Set device
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
        
    if rank == 0:
        print(f"[{args.experiment_id}] Starting DDP. World size: {world_size}, Backend: {'nccl' if torch.cuda.is_available() else 'gloo'}")

    # Load experiment spec
    with open(args.spec_path, "r") as f:
        spec_dict = json.load(f)
    spec = ExperimentSpec(**spec_dict)

    # Redis Queue for Rank 0
    queue = FlowMLQueue() if rank == 0 else None

    # Load datasets
    train_dataset = get_dataset(spec.dataset_type, train=True)
    val_dataset = get_dataset(spec.dataset_type, train=False)

    # Distributed Samplers
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True
    )
    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False
    )

    # Data loaders
    # Note: Pin memory for faster GPU training if available
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=spec.hyperparams.batch_size,
        sampler=train_sampler,
        num_workers=0,
        pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=spec.hyperparams.batch_size,
        sampler=val_sampler,
        num_workers=0,
        pin_memory=pin_memory
    )

    # Create model and wrap in DDP
    model = get_model(spec.model_type).to(device)
    if torch.cuda.is_available():
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    else:
        model = nn.parallel.DistributedDataParallel(model)  # gloo CPU

    optimizer = optim.Adam(model.parameters(), lr=spec.hyperparams.learning_rate)
    criterion = nn.CrossEntropyLoss()

    total_epochs = spec.hyperparams.epochs
    artifact_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", args.experiment_id)
    
    if rank == 0:
        os.makedirs(artifact_dir, exist_ok=True)
        print(f"[{args.experiment_id}] Training starting for {total_epochs} epochs...")

    step = 0
    for epoch in range(1, total_epochs + 1):
        # Set epoch on DistributedSampler to ensure shuffling is different each epoch
        train_sampler.set_epoch(epoch)
        model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            step += 1

        # Aggregate training loss and accuracy from all processes
        total_loss = sum_tensor(running_loss, device)
        total_correct = sum_tensor(correct, device)
        total_samples = sum_tensor(total, device)
        
        avg_train_loss = total_loss / max(1.0, total_samples)
        avg_train_acc = total_correct / max(1.0, total_samples)

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                val_loss += loss.item() * data.size(0)
                _, predicted = output.max(1)
                val_total += target.size(0)
                val_correct += predicted.eq(target).sum().item()

        # Aggregate validation metrics
        total_val_loss = sum_tensor(val_loss, device)
        total_val_correct = sum_tensor(val_correct, device)
        total_val_samples = sum_tensor(val_total, device)

        avg_val_loss = total_val_loss / max(1.0, total_val_samples)
        avg_val_acc = total_val_correct / max(1.0, total_val_samples)

        if rank == 0:
            print(f"[{args.experiment_id}] Epoch {epoch}/{total_epochs} | Train Loss: {avg_train_loss:.4f} Acc: {avg_train_acc:.4f} | Val Loss: {avg_val_loss:.4f} Acc: {avg_val_acc:.4f}")
            # Report metrics to Redis
            queue.add_metric(
                exp_id=args.experiment_id,
                epoch=epoch,
                step=step,  # This step count is rank-specific but epoch-aligned
                loss=avg_val_loss,
                accuracy=avg_val_acc
            )

    # Save model checkpoint (only Rank 0 saves the model checkpoint)
    if rank == 0:
        checkpoint_path = os.path.join(artifact_dir, "model.pt")
        # Unwrap DDP wrapper model to save state_dict correctly
        torch.save(model.module.state_dict(), checkpoint_path)
        print(f"[{args.experiment_id}] Saved model checkpoint to {checkpoint_path}")

    cleanup_ddp()

if __name__ == "__main__":
    main()
