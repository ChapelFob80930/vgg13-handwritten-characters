"""Score a checkpoint on the held-out test split and draw the result figures."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from vgg13char.data import make_loaders
from vgg13char.model import CLASSES, VGG13Small


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", default="models/vgg13_chars.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = make_loaders(args.data)
    assert "".join(test_loader.dataset.dataset.classes) == CLASSES
    model = VGG13Small().to(device).eval()
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))

    y_true, y_pred, losses = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x.to(device)).cpu()
            losses.append(F.cross_entropy(logits, y).item())
            y_true += y.tolist()
            y_pred += logits.argmax(-1).tolist()

    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred)
    per_class = cm.diagonal() / cm.sum(1)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = [(CLASSES[i], CLASSES[j], int(off[i, j]), int(cm[i].sum()))
             for i, j in zip(*np.unravel_index(np.argsort(off, None)[::-1][:8], off.shape))]
    metrics = {
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))),
        "macro_precision": precision, "macro_recall": recall, "macro_f1": f1,
        "test_loss": float(np.mean(losses)),
        "per_class": dict(zip(CLASSES, per_class.round(4).tolist())),
        "top_confusions (true, predicted, count, total)": pairs,
    }
    print(json.dumps(metrics, indent=2))
    with open("assets/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    fig, ax = plt.subplots(figsize=(11, 10))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(36), CLASSES)
    ax.set_yticks(range(36), CLASSES)
    ax.set(xlabel="Predicted", ylabel="True", title="Test confusion matrix")
    for i, j in zip(*np.nonzero(off >= 20)):
        ax.text(j, i, off[i, j], ha="center", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig("assets/confusion_matrix.png", dpi=140)

    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.bar(list(CLASSES), per_class * 100,
           color=["#d9534f" if v < 0.8 else "#3b6fb6" for v in per_class])
    ax.set(ylabel="Recall (%)", ylim=(0, 100), title="Per-class test recall (red: below 80%)")
    fig.tight_layout()
    fig.savefig("assets/per_class_recall.png", dpi=140)


if __name__ == "__main__":
    main()
