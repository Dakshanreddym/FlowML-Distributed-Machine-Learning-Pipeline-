import os
import torch
from torch.utils.data import TensorDataset, Dataset
from torchvision import datasets, transforms

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

def download_only_dataset(dataset_name: str):
    """
    Downloads the dataset in a single thread/process to avoid concurrent write issues.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    if dataset_name == "MNIST":
        datasets.MNIST(DATA_DIR, train=True, download=True)
        datasets.MNIST(DATA_DIR, train=False, download=True)
    elif dataset_name == "FashionMNIST":
        datasets.FashionMNIST(DATA_DIR, train=True, download=True)
        datasets.FashionMNIST(DATA_DIR, train=False, download=True)

def get_dataset(dataset_name: str, train: bool = True) -> Dataset:
    os.makedirs(DATA_DIR, exist_ok=True)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    if dataset_name == "MNIST":
        return datasets.MNIST(DATA_DIR, train=train, transform=transform, download=True)
    elif dataset_name == "FashionMNIST":
        return datasets.FashionMNIST(DATA_DIR, train=train, transform=transform, download=True)
    elif dataset_name == "synthetic":
        # Generate stable synthetic data
        num_samples = 2000 if train else 500
        # Set seed for repeatability
        torch.manual_seed(42 if train else 24)
        
        # 1 channel 28x28 image features
        x = torch.randn(num_samples, 1, 28, 28)
        # Class labels 0 to 9
        y = torch.randint(0, 10, (num_samples,))
        
        return TensorDataset(x, y)
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")
