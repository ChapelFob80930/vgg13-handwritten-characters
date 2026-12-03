"""Train VGG13Small: Adam, reduce-on-plateau scheduler, early stopping."""

import argparse
import time

import torch
import torch.nn as nn
import torch.optim as optim

from vgg13char.data import make_loaders
from vgg13char.model import VGG13Small


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over loader; trains when an optimizer is given."""
    model.train(optimizer is not None)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            correct += (logits.argmax(-1) == y).sum().item()
            seen += y.size(0)
    return total_loss / len(loader), correct / seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="folder with 36 class subfolders")
    parser.add_argument("--out", default="models/vgg13_retrained.pth")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    torch.manual_seed(17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _ = make_loaders(args.data)

    model = VGG13Small().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.1, patience=5)

    best, stale, start = 0.0, 0, time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device)
        scheduler.step(val_acc)
        print(f"epoch {epoch:3d} | train {train_loss:.4f} / {train_acc:.4f} "
              f"| val {val_loss:.4f} / {val_acc:.4f}")
        if val_acc > best:
            best, stale = val_acc, 0
            torch.save(model.state_dict(), args.out)
        else:
            stale += 1
            if stale == args.patience:
                break

    print(f"best val acc {best:.4f} in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
