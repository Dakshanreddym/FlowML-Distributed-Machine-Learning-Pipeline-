import os
import sys
import pytest
import torch
import torch.nn as nn

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worker.model_defs import get_model, SimpleCNN, SimpleMLP
from worker.dataset import get_dataset

def test_model_definitions():
    # Test CNN
    cnn = get_model("cnn")
    assert isinstance(cnn, SimpleCNN)
    
    # Check CNN forward pass with batch of 4 images
    # Shape: [batch, channel, height, width]
    x_cnn = torch.randn(4, 1, 28, 28)
    out_cnn = cnn(x_cnn)
    assert out_cnn.shape == (4, 10)
    
    # Test MLP
    mlp = get_model("mlp")
    assert isinstance(mlp, SimpleMLP)
    
    # Check MLP forward pass
    x_mlp = torch.randn(4, 784)
    out_mlp = mlp(x_mlp)
    assert out_mlp.shape == (4, 10)

def test_dataset_synthetic():
    train_ds = get_dataset("synthetic", train=True)
    val_ds = get_dataset("synthetic", train=False)
    
    assert len(train_ds) == 2000
    assert len(val_ds) == 500
    
    # Verify shape of first sample
    x, y = train_ds[0]
    assert x.shape == (1, 28, 28)
    assert isinstance(y, torch.Tensor) or isinstance(y, int) or isinstance(y, (int, torch.LongTensor))

def test_training_iteration():
    # Verify a single optimizer update step compiles and executes
    model = get_model("cnn")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    x = torch.randn(2, 1, 28, 28)
    y = torch.tensor([1, 4], dtype=torch.long)
    
    # Forward pass
    output = model(x)
    loss = criterion(output, y)
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    assert loss.item() > 0
    print("Backward pass verified successfully!")
