# ECE 57000 — Residual Learning Reproduction
**Revisiting the Degradation Problem: A Minimal Reproduction of Residual Learning**

Reproduces the degradation problem from He et al. (2016) on CIFAR-10 by comparing plain
convolutional networks and residual networks (ResNets) across depths of 3, 6, and 9 blocks.

---

## Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.0
- torchvision ≥ 0.15
- pandas
- matplotlib

Install all dependencies with:

```bash
pip install torch torchvision pandas matplotlib
```

> **Note:** CIFAR-10 (~170 MB) is downloaded automatically on first run via `torchvision`.

---

## Project Structure

```
.
├── train_resnet_vs_plain.py   # Main training and evaluation script
├── results.csv                # Generated after running — one row per (model, depth, epoch)
├── plots/
│   ├── final_test_acc_vs_depth.png       # Figure 1: accuracy vs depth comparison
│   └── test_loss_blocks_{3,6,9}.png      # Figure 2: per-depth training curves
└── README.md
```

---

## Quickstart

Run all experiments (6 models × 10 epochs) with default settings:

```bash
python train_resnet_vs_plain.py
```

This will:
1. Download CIFAR-10 to `./data/` (first run only)
2. Train plain and ResNet models at depths 3, 6, and 9
3. Save results to `results.csv`
4. Generate plots in `./plots/`

Expected runtime: ~3–5 minutes on CPU, ~1 minute on GPU.

---

## Configuration

All hyperparameters are controlled via the `Cfg` dataclass at the top of the script.
The default values used in the paper's experiments are:

| Parameter        | Value   | Description                                      |
|------------------|---------|--------------------------------------------------|
| `epochs`         | 10      | Training epochs per model                        |
| `train_subset`   | 5000    | Number of training images sampled from CIFAR-10  |
| `test_subset`    | 2000    | Number of test images used for evaluation        |
| `batch_size`     | 128     | Mini-batch size                                  |
| `lr`             | 0.1     | SGD learning rate                                |
| `momentum`       | 0.9     | SGD momentum (hardcoded in optimizer)            |
| `weight_decay`   | 5e-4    | L2 regularization                                |
| `width`          | 16      | Number of channels in all convolutional layers   |
| `seed`           | 0       | Random seed for data sampling and initialization |
| `eval_every`     | 2       | Evaluate on test set every N epochs              |
| `no_aug`         | True    | Disable data augmentation for controlled comparison |
| `num_workers`    | 0       | DataLoader workers (0 = single-threaded, safest) |

To override any value, edit the `Cfg(...)` call in the `__main__` block at the bottom of the script.

---

## Outputs

### `results.csv`

One row per evaluated epoch, with columns:

| Column    | Description                            |
|-----------|----------------------------------------|
| `kind`    | `"plain"` or `"resnet"`               |
| `blocks`  | Number of convolutional blocks (3/6/9) |
| `epoch`   | Epoch index (0-based)                  |
| `tr_loss` | Training cross-entropy loss            |
| `tr_acc`  | Training accuracy (fraction)           |
| `te_loss` | Test cross-entropy loss                |
| `te_acc`  | Test accuracy (fraction)               |
| `params`  | Trainable parameter count              |

### `plots/`

- **`final_test_acc_vs_depth.png`** — Final test accuracy vs. number of blocks for both architectures. Shows the degradation curve for plain networks and monotonic improvement for ResNets.
- **`test_loss_blocks_{N}.png`** — Per-epoch test loss curves at each depth, one file per depth value.

---

## Model Architecture

Both architectures share the same macro-structure:

```
Input (3×32×32)
  → Stem: Conv(3×3, 16 ch) → BN → ReLU
  → N × [Block]
  → Global Average Pooling
  → Linear(16 → 10)
```

The only difference between model families is the block type:

**Plain block** — direct mapping, no shortcut:
```
x → Conv → BN → ReLU → Conv → BN → ReLU → y
```

**Residual block** — identity shortcut added before final activation:
```
x → Conv → BN → ReLU → Conv → BN → (+x) → ReLU → y
```

Parameter counts (width=16):

| Depth (blocks) | Parameters |
|:--------------:|:----------:|
| 3              | 14,650     |
| 6              | 28,666     |
| 9              | 42,682     |

Plain and ResNet models at the same depth have **identical parameter counts**.

---

## Reproducing Paper Results

The key experimental claim is:

> Plain networks degrade as depth increases; ResNets improve monotonically.

Running `python train_resnet_vs_plain.py` with default settings reproduces this qualitative
trend. Minor numerical differences from reported values are expected due to random
initialization and dataset sampling — these are controlled by `cfg.seed`.

To exactly match the hyperparameters described in the paper (lr=0.01, batch_size=64, train_subset=10000), update the `Cfg` in the `__main__` block:

```python
cfg = Cfg(
    epochs=10,
    train_subset=10000,
    test_subset=2000,
    lr=0.01,
    batch_size=64,
    width=16,
    seed=42,
    eval_every=2,
    no_aug=True,
    num_workers=0,
)
```

---

## Key Functions

| Function             | Description                                              |
|----------------------|----------------------------------------------------------|
| `build_model()`      | Constructs a plain or ResNet model at a given depth      |
| `make_loaders()`     | Creates train/test DataLoaders with optional subsetting  |
| `train_one_epoch()`  | Runs one epoch of SGD training                           |
| `evaluate()`         | Computes loss and accuracy on a DataLoader               |
| `run_experiment()`   | Full training run for one (architecture, depth) pair     |
| `save_rows_csv()`    | Saves collected result rows to CSV                       |
| `plot_results()`     | Loads CSV and generates both figure types                |

---

## Reference

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition.
In *Proceedings of CVPR*, pp. 770–778.

An LLM was used to help create the formatting of this README with the prompt: Create the formatting of this README based on my codebase
