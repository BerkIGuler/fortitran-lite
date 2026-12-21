"""Train FortiTran (or Tran) on clean channels with noise added at runtime.

    python train.py --config configs/fortitran_small.yaml

Writes runs/<name>/ with the config, the best checkpoint, the loss history
(history.csv) and a plot of the training and validation loss (loss.png).
"""
import argparse
import csv
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from fortitran import build_model, build_pilots, load_config
from fortitran.data import load_channels, noisy_pilots, nmse, to_db


def complex_mse(h_hat, h):
    """MSE on the real and imaginary parts, as in the original training code."""
    return torch.nn.functional.mse_loss(torch.view_as_real(h_hat), torch.view_as_real(h))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fortitran_small.yaml")
    parser.add_argument("--data-dir", help="overrides train.data_dir of the config")
    parser.add_argument("--name", help="run name (default: config name and time)")
    parser.add_argument("--seed", type=int, help="overrides train.seed of the config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tc = cfg["train"]
    if args.seed is not None:
        tc["seed"] = args.seed
    data_dir = Path(args.data_dir or tc["data_dir"])
    name = args.name or f"{Path(args.config).stem}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = Path("runs") / name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    torch.set_num_threads(tc["num_threads"])
    random.seed(tc["seed"])
    np.random.seed(tc["seed"])
    torch.manual_seed(tc["seed"])

    pilots = build_pilots(cfg)
    model = build_model(cfg)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    h_train = load_channels(data_dir / "train.npz")
    h_val = load_channels(data_dir / "val.npz")
    print(f"Train: {len(h_train)} channels, val: {len(h_val)} channels")

    # The validation set gets one fixed SNR and noise per channel, so that its loss is comparable between epochs
    snr_min, snr_max = tc["snr_db"]
    g = torch.Generator().manual_seed(tc["val_seed"])
    snr_val = snr_min + (snr_max - snr_min) * torch.rand(len(h_val), generator=g)
    x_val = noisy_pilots(h_val, pilots, snr_val, generator=g)

    optimizer = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=tc["lr_decay"])
    g_train = torch.Generator().manual_seed(tc["seed"])

    history = []
    best_val, epochs_without_gain = float("inf"), 0
    for epoch in range(1, tc["max_epochs"] + 1):
        start = time.time()
        model.train()
        train_loss = 0.0
        order = torch.randperm(len(h_train), generator=g_train)
        for i in range(0, len(order), tc["batch_size"]):
            h = h_train[order[i:i + tc["batch_size"]]]
            snr = snr_min + (snr_max - snr_min) * torch.rand(len(h), generator=g_train)
            x = noisy_pilots(h, pilots, snr, generator=g_train)
            loss = complex_mse(model(x), h)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(h)
        scheduler.step()
        train_loss /= len(h_train)

        model.eval()
        with torch.no_grad():
            h_hat = torch.cat([model(x_val[i:i + 256]) for i in range(0, len(x_val), 256)])
        val_loss = complex_mse(h_hat, h_val).item()
        val_nmse_db = to_db(nmse(h_hat, h_val))

        history.append((epoch, train_loss, val_loss, val_nmse_db))
        print(f"Epoch {epoch:3d}  train loss {train_loss:.5f}  val loss {val_loss:.5f}  "
              f"val NMSE {val_nmse_db:6.2f} dB  ({time.time() - start:.1f} s)", flush=True)

        if val_loss < best_val:
            best_val, epochs_without_gain = val_loss, 0
            torch.save({"config": cfg, "epoch": epoch, "model": model.state_dict()}, run_dir / "best.pt")
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= tc["patience"]:
                print(f"Early stop: no better validation loss in {tc['patience']} epochs")
                break

    with open(run_dir / "history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_nmse_db"])
        writer.writerows(history)

    epochs, train_losses, val_losses, _ = zip(*history)
    plt.figure(figsize=(6, 4))
    plt.semilogy(epochs, train_losses, label="train")
    plt.semilogy(epochs, val_losses, label="validation")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(run_dir / "loss.png", dpi=150)
    print(f"Best validation loss {best_val:.5f}. Saved to {run_dir}")


if __name__ == "__main__":
    main()
