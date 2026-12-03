<div align="center">

# ✍️ VGG-13 for Handwritten Characters

**VGG configuration B rebuilt from scratch in PyTorch, shrunk to read 28×28 digits and capital letters.**

[![Live demo](https://img.shields.io/badge/▶_Live_demo-draw_a_character-2ea44f?style=for-the-badge)](https://chapelfob80930.github.io/vgg13-handwritten-characters/)

![PyTorch](https://img.shields.io/badge/PyTorch-from_scratch-ee4c2c?logo=pytorch&logoColor=white)
![Test accuracy](https://img.shields.io/badge/test_accuracy-91.94%25-blue)
![Classes](https://img.shields.io/badge/classes-36-8a2be2)
![ONNX](https://img.shields.io/badge/ONNX-runs_in_browser-005ced?logo=onnx&logoColor=white)

<img src="assets/samples.png" alt="One sample of each of the 36 classes" width="760">

</div>

## At a glance

| Test accuracy | Macro F1 | Macro precision | Test loss | Parameters |
|:-:|:-:|:-:|:-:|:-:|
| **91.94%** | 0.919 | 0.922 | 0.357 | 10.66 M |

**Data:** 100,800 grayscale 28×28 images, 36 balanced classes (0–9, A–Z), 2,800 each, derived from [EMNIST](https://arxiv.org/abs/1702.05373). Stratified 70 / 15 / 15 split, seed 42. The dataset is not included in this repo.

## Why the original network doesn't fit

VGG-13 expects 224×224 images and halves them five times. A 28×28 image goes 28 → 14 → 7 → 3 → 1 → **0**, so the fifth pooling layer has nothing left to pool, and four poolings would leave a single pixel.

| | Original (config B) | This version |
|---|---|---|
| Input | 3 × 224 × 224 | 1 × 28 × 28 |
| 3×3 convolutions | 10 | 10 (same widths) |
| Max-pooling layers | 5 | **3** |
| Flattened features | 25,088 | 4,608 |
| Fully connected | 4096 → 4096 → 1000 | **256 → 256 → 36** |
| Parameters | ~133 M | **10.66 M** |

## Architecture

```mermaid
flowchart TB
    I([Input 1×28×28]) --> B1["Block 1: 2 × conv 64<br/>+ pool → 64×14×14"]
    B1 --> B2["Block 2: 2 × conv 128<br/>+ pool → 128×7×7"]
    B2 --> B3["Block 3: 2 × conv 256<br/>+ pool → 256×3×3"]
    B3 --> B4["Block 4: 2 × conv 512<br/>pool removed → 512×3×3"]
    B4 --> B5["Block 5: 2 × conv 512<br/>pool removed → 512×3×3"]
    B5 --> F[Flatten 4608]
    F --> C1["FC 256 + ReLU + Dropout 0.5"]
    C1 --> C2["FC 256 + ReLU + Dropout 0.5"]
    C2 --> O([36 classes])
    classDef changed fill:#fde68a,stroke:#b45309,color:#111
    class B4,B5,C1,C2,O changed
```

Highlighted nodes differ from the original. Every convolution is 3×3 with padding 1, followed by ReLU.

<details>
<summary><b>Where the parameters live</b></summary>

| Part | Parameters | Share |
|---|--:|--:|
| 10 convolution layers | 9,403,840 | 88.2% |
| 3 fully connected layers | 1,254,948 | 11.8% |
| **Total** | **10,658,788** | 100% |

In the original, the fully connected layers dominate. Shrinking them moves the weight to the convolutions.
</details>

## Training

```mermaid
flowchart LR
    D[(36 class folders)] --> P[Grayscale, scale to 0–1] --> S[Stratified 70/15/15]
    S --> T["Adam, lr 1e-4, batch 256"] --> V{Val accuracy<br/>improved?}
    V -- yes --> K[Save checkpoint] --> T
    V -- "no for 15 epochs" --> E[Stop] --> R[Score test set]
```

- Cross-entropy loss, `ReduceLROnPlateau` (×0.1 after 5 stalled epochs)
- Stopped after 52 epochs; best checkpoint at **epoch 37** (91.47% validation)
- 1,750 s of training on a CUDA GPU

![Training curves](assets/training_curves.png)

**It does overfit.** Validation loss bottomed out at epoch 14 (0.270) and rose to 0.432 by the end, while training accuracy reached 96%. Validation accuracy kept inching up (90.2% → 91.5%), so selecting on accuracy picked a later checkpoint with higher loss (0.360). Full log: [`docs/training_log.txt`](docs/training_log.txt).

## Where it fails

![Per-class recall](assets/per_class_recall.png)

| True | Predicted as | Errors out of 420 |
|:-:|:-:|--:|
| O | 0 | 172 |
| L | 1 | 150 |
| I | 1 | 91 |
| 0 | O | 70 |
| L | I | 64 |

**L is recognised only 47% of the time and O 57%.** These shapes can be nearly identical once cropped to 28×28 with no surrounding text, so a deeper network alone is unlikely to fix them.

<details>
<summary><b>Full confusion matrix</b></summary>

![Confusion matrix](assets/confusion_matrix.png)
</details>

## Was the depth worth it?

Compared on the same split with a small two-convolution CNN ([`baseline.py`](baseline.py): 32 and 64 filters, one 128-wide dense layer):

| Model | Parameters | Val accuracy | Test accuracy | Macro F1 |
|---|--:|--:|--:|--:|
| Baseline CNN | 424,996 | 91.14% | 90.98% | 0.909 |
| VGG-13 (this repo) | 10,658,788 | 91.47% | **91.94%** | 0.919 |

**+0.96 points for about 25× the parameters.** For this task the small model is the better trade unless that last point matters. This is a single run of each, with no variance estimate. The two used different learning rates (1e-3 baseline, 1e-4 VGG-13) and early-stopping patience (5 and 15), and ran on different hardware, so training times are not compared. Baseline log: [`docs/baseline_log.txt`](docs/baseline_log.txt).

## Experiment notebook

[`notebooks/vgg13_vs_baseline.ipynb`](notebooks/vgg13_vs_baseline.ipynb) builds both models, trains the baseline and compares them on the test split. Set the `DATA_DIR` environment variable to your dataset folder, and `RETRAIN_VGG=1` to train VGG-13 too.

## Try it

**In the browser:** [draw a character](https://chapelfob80930.github.io/vgg13-handwritten-characters/). The model runs locally through ONNX Runtime Web.

<img src="assets/demo.png" alt="Browser demo recognising a drawn Z" width="620">

**Locally:**

```bash
git clone https://github.com/ChapelFob80930/vgg13-handwritten-characters.git
cd vgg13-handwritten-characters
pip install -r requirements.txt

# --data is a folder with one subfolder per class: 0..9, A..Z
python evaluate.py --data path/to/dataset   # metrics and figures
python train.py    --data path/to/dataset   # retrain
python baseline.py --data path/to/dataset   # small CNN for comparison
python export_onnx.py                       # rebuild the browser model
```

<details>
<summary><b>Repository layout</b></summary>

```
vgg13char/        model definitions (original + adapted) and data split
train.py          training loop with early stopping
baseline.py       small CNN used for comparison
evaluate.py       test metrics, confusion matrix, per-class recall
export_onnx.py    half-precision ONNX export
models/           trained checkpoint (43 MB)
docs/             browser demo (GitHub Pages) and training log
assets/           figures used above
```
</details>

## Next experiments

- [ ] Batch normalisation after each convolution
- [ ] Weight decay and light augmentation (small rotations and shifts) against the overfitting
- [ ] Select checkpoints on validation loss and compare
- [ ] Several seeds, to see whether the gap over the baseline holds

## References

- Simonyan & Zisserman, [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556)
- Cohen et al., [EMNIST: an extension of MNIST to handwritten letters](https://arxiv.org/abs/1702.05373)
