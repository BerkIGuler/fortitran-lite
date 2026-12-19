"""Test NMSE against SNR for a trained model and the LS baseline.

    python evaluate.py --checkpoint runs/<name>/best.pt

Writes nmse_vs_snr.csv and nmse_vs_snr.png next to the checkpoint.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from fortitran import build_model, build_pilots
from fortitran.data import LSInterpolator, load_channels, noisy_pilots, nmse, to_db


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", help="overrides train.data_dir of the config")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    torch.set_num_threads(cfg["train"]["num_threads"])
    pilots = build_pilots(cfg)
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    ls = LSInterpolator(pilots)
    name = "FortiTran" if cfg["model"].get("conv_blocks", True) else "Tran"

    h_test = load_channels(Path(args.data_dir or cfg["train"]["data_dir"]) / "test.npz")
    print(f"Test: {len(h_test)} channels, checkpoint of epoch {ckpt['epoch']}")

    rows = []
    for i, snr_db in enumerate(cfg["test"]["snr_db"]):
        g = torch.Generator().manual_seed(cfg["test"]["seed"] + i)
        x = noisy_pilots(h_test, pilots, torch.full((len(h_test),), float(snr_db)), generator=g)
        with torch.no_grad():
            h_model = torch.cat([model(x[i:i + 256]) for i in range(0, len(x), 256)])
        row = (snr_db, to_db(nmse(h_model, h_test)), to_db(nmse(ls(x), h_test)))
        rows.append(row)
        print(f"SNR {snr_db:4.1f} dB  {name} {row[1]:7.2f} dB  LS {row[2]:7.2f} dB")

    out_dir = Path(args.checkpoint).parent
    with open(out_dir / "nmse_vs_snr.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["snr_db", "model_nmse_db", "ls_nmse_db"])
        writer.writerows(rows)

    snr, model_db, ls_db = zip(*rows)
    plt.figure(figsize=(6, 4))
    plt.plot(snr, ls_db, "s--", label="LS (linear interpolation)")
    plt.plot(snr, model_db, "o-", label=name)
    plt.xlabel("SNR (dB)")
    plt.ylabel("NMSE (dB)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "nmse_vs_snr.png", dpi=150)
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
