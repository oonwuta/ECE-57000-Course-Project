"""ResNet vs plain CNN on CIFAR-10 — degradation problem reproduction.

Trains plain convolutional networks and residual networks (ResNets) at depths
of 3, 6, and 9 blocks on a fixed CIFAR-10 subset, holding all hyperparameters
constant. Reproduces the degradation phenomenon from He et al. (2016): plain
networks degrade in accuracy as depth increases, while ResNets improve.

Usage:
    python train_resnet_vs_plain.py

Outputs:
    results.csv          — per-epoch metrics for all (architecture, depth) pairs
    plots/               — final accuracy vs depth and per-depth training curves

Reference:
    He et al. "Deep Residual Learning for Image Recognition." CVPR 2016.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import csv
import os

import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


@dataclass
class Cfg:
    device: str = "cpu"
    epochs: int = 10
    batch_size: int = 64 
    lr: float = 0.01
    weight_decay: float = 5e-4
    seed: int = 42 

    train_subset: int | None = 10000 
    test_subset: int | None = 2000
    eval_every: int = 2
    no_aug: bool = True
    width: int = 16
    num_workers: int = 0

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class PlainBlock(nn.Module):

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        return out


class BasicBlock(nn.Module):

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.proj = (
            nn.Identity()
            if (c_in == c_out and stride == 1)
            else nn.Conv2d(c_in, c_out, 1, stride, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.proj(x)
        return F.relu(out)


class TinyCifarNet(nn.Module):
    def __init__(
        self,
        block: type[nn.Module],
        n_blocks: int,
        width: int = 16,
        num_classes: int = 10
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[block(width, width, 1) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(cfg: Cfg) -> tuple[DataLoader, DataLoader]:
    from torchvision import datasets, transforms
    from torch.utils.data import Subset
    import numpy as np

    normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

    if cfg.no_aug:
        tf_train = transforms.Compose([transforms.ToTensor(), normalize])
    else:
        tf_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    tf_test = transforms.Compose([transforms.ToTensor(), normalize])

    try:
        train_ds = datasets.CIFAR10(root="./data", train=True, download=True, transform=tf_train)
        test_ds = datasets.CIFAR10(root="./data", train=False, download=True, transform=tf_test)
    except Exception as exc:
        raise RuntimeError(
            "Failed to load CIFAR-10. Ensure you have an internet connection for the "
            "first run, or place the dataset manually in './data/cifar-10-batches-py/'."
        ) from exc

    rng = np.random.RandomState(cfg.seed)

    if cfg.train_subset is not None:
        idx = rng.choice(len(train_ds), size=cfg.train_subset, replace=False)
        train_ds = Subset(train_ds, idx)

    if cfg.test_subset is not None:
        idx = rng.choice(len(test_ds), size=cfg.test_subset, replace=False)
        test_ds = Subset(test_ds, idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers
    )
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> tuple[float, float]:
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, total_correct / total


def train_one_epoch(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    loader: DataLoader,
    device: str
) -> tuple[float, float]:
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        total_loss += loss.item() * x.size(0)
        total_correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, total_correct / total


def build_model(kind: Literal["plain", "resnet"], n_blocks: int, width: int) -> nn.Module:
    block = PlainBlock if kind == "plain" else BasicBlock
    return TinyCifarNet(block=block, n_blocks=n_blocks, width=width)


def run_experiment(kind: Literal["plain", "resnet"], n_blocks: int, cfg: Cfg):
    #Train one (architecture, depth) model and return per-epoch result rows.
    set_seed(cfg.seed)
    train_loader, test_loader = make_loaders(cfg)
    model = build_model(kind, n_blocks, width=cfg.width).to(cfg.device)
    param_count = count_params(model)
    opt = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=0.9,
        weight_decay=cfg.weight_decay
    )

    rows = []
    for ep in range(cfg.epochs):
        tr_loss, tr_acc = train_one_epoch(model, opt, train_loader, cfg.device)

        if (ep % cfg.eval_every) == 0 or (ep == cfg.epochs - 1):
            te_loss, te_acc = evaluate(model, test_loader, cfg.device)
            row = {
                "kind": kind,
                "blocks": n_blocks,
                "epoch": ep,
                "tr_loss": tr_loss,
                "tr_acc": tr_acc,
                "te_loss": te_loss,
                "te_acc": te_acc,
                "params": param_count,
            }
            rows.append(row)
            print(row)

    return rows


def save_rows_csv(rows, path="results.csv"):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_results(csv_path="results.csv", out_dir="plots"):
    #Load results CSV and generate both paper figures.
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # Figure 2: per-epoch test ACCURACY curves for each depth
    for blocks in sorted(df["blocks"].unique()):
        sub = df[df["blocks"] == blocks]
        plt.figure()
        for kind in ["plain", "resnet"]:
            cur = sub[sub["kind"] == kind]
            plt.plot(cur["epoch"], cur["te_acc"], marker="o", label=kind)  # fixed: te_acc not te_loss
        plt.xlabel("Epoch")
        plt.ylabel("Test Accuracy")
        plt.title(f"Test Accuracy: Plain vs ResNet (blocks={blocks})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"test_acc_blocks_{blocks}.png"))
        plt.close()

    param_df = df.groupby(["kind", "blocks"])["params"].first().reset_index()
    print("\nParameter counts:")
    print(param_df)
    # Plot 2: final test accuracy vs depth
    final_df = (
        df.sort_values("epoch")
          .groupby(["kind", "blocks"], as_index=False)
          .tail(1)
          .sort_values(["kind", "blocks"])
    )

    plt.figure()
    for kind in ["plain", "resnet"]:
        cur = final_df[final_df["kind"] == kind]
        plt.plot(cur["blocks"], cur["te_acc"], marker="o", label=kind)
    plt.xlabel("Number of Blocks")
    plt.ylabel("Final Test Accuracy")
    plt.title("Final Test Accuracy vs Depth")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "final_test_acc_vs_depth.png"))
    plt.close()

    print("\nFinal rows used for depth comparison:")
    print(final_df[["kind", "blocks", "epoch", "tr_acc", "te_acc"]])


if __name__ == "__main__":
    cfg = Cfg(
        epochs=10,
        train_subset=10000,
        test_subset=2000,
        lr=0.01,
        batch_size=64,
        seed=42,
        width=16,
        eval_every=2,
        no_aug=True,
        num_workers=0,
    )

    all_rows = []

    for blocks in [3, 6, 9]:
        all_rows += run_experiment("plain", blocks, cfg)
        all_rows += run_experiment("resnet", blocks, cfg)

    save_rows_csv(all_rows, "results.csv")
    plot_results("results.csv", out_dir="plots")