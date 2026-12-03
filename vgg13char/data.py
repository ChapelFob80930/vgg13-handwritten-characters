"""ImageFolder loading and the stratified 70/15/15 split."""

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SPLIT_SEED = 42


def make_loaders(root, batch_size=256):
    """Return (train, val, test) loaders for a folder with one subfolder per class."""
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),                      # scales pixels to [0, 1]
    ])
    dataset = datasets.ImageFolder(root=root, transform=transform)
    labels = np.array(dataset.targets)
    indices = np.arange(len(dataset))

    train_idx, rest = train_test_split(
        indices, test_size=0.30, random_state=SPLIT_SEED, stratify=labels)
    val_idx, test_idx = train_test_split(
        rest, test_size=0.50, random_state=SPLIT_SEED, stratify=labels[rest])

    return tuple(
        DataLoader(Subset(dataset, idx), batch_size=batch_size, shuffle=shuffle)
        for idx, shuffle in ((train_idx, True), (val_idx, False), (test_idx, False))
    )
