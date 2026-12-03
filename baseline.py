"""Small two-convolution CNN, trained on the same split, as a reference point for VGG-13."""

import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from train import run_epoch
from vgg13char.data import make_loaders


def build_baseline():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 32 x 14 x 14
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 64 x 7 x 7
        nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(128, 36),
    )


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    args = parser.parse_args()

    torch.manual_seed(17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = make_loaders(args.data)
    model = build_baseline().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best, best_state, stale = 0.0, None, 0
    for epoch in range(1, 41):
        run_epoch(model, train_loader, loss_fn, device, optimizer)
        _, val_acc = run_epoch(model, val_loader, loss_fn, device)
        print(f"epoch {epoch:2d} | val acc {val_acc:.4f}", flush=True)
        if val_acc > best:
            best, stale = val_acc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale == 5:
                break

    model.load_state_dict(best_state)
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            y_true += y.tolist()
            y_pred += model(x.to(device)).argmax(-1).cpu().tolist()
    result = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs_run": epoch,
        "val_accuracy": best,
        "test_accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))),
        "test_macro_f1": f1_score(y_true, y_pred, average="macro"),
    }
    print(json.dumps(result, indent=2))
    with open("assets/baseline_metrics.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
