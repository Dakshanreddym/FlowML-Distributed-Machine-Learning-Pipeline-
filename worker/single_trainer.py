import os
import sys
import json
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Add project root to path to allow absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worker.model_defs import get_model
from worker.dataset import get_dataset
from api.queue import FlowMLQueue
from api.models import ExperimentSpec

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", type=str, required=True, help="Experiment ID")
    parser.add_argument("--spec-path", type=str, required=True, help="Path to JSON file containing spec")
    args = parser.parse_args()

    # Load experiment spec
    with open(args.spec_path, "r") as f:
        spec_dict = json.load(f)
    spec = ExperimentSpec(**spec_dict)

    # Initialize queue interface to push metrics
    queue = FlowMLQueue()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.experiment_id}] Training single process on device: {device}")

    # Load datasets
    train_dataset = get_dataset(spec.dataset_type, train=True)
    val_dataset = get_dataset(spec.dataset_type, train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=spec.hyperparams.batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=spec.hyperparams.batch_size,
        shuffle=False,
        num_workers=0
    )

    # Create model
    model = get_model(spec.model_type).to(device)
    optimizer = optim.Adam(model.parameters(), lr=spec.hyperparams.learning_rate)
    criterion = nn.CrossEntropyLoss()

    total_epochs = spec.hyperparams.epochs
    artifact_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", args.experiment_id)
    os.makedirs(artifact_dir, exist_ok=True)

    print(f"[{args.experiment_id}] Starting training: {total_epochs} epochs")
    step = 0
    
    for epoch in range(1, total_epochs + 1):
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

        train_loss = running_loss / total
        train_acc = correct / total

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

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total

        print(f"[{args.experiment_id}] Epoch {epoch}/{total_epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}")
        
        # Report metrics to Redis
        queue.add_metric(
            exp_id=args.experiment_id,
            epoch=epoch,
            step=step,
            loss=epoch_val_loss,
            accuracy=epoch_val_acc
        )

    # Save model checkpoint
    checkpoint_path = os.path.join(artifact_dir, "model.pt")
    torch.save(model.state_dict(), checkpoint_path)
    print(f"[{args.experiment_id}] Saved model checkpoint to {checkpoint_path}")

if __name__ == "__main__":
    main()
