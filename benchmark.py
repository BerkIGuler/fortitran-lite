"""Inference latency and throughput of FortiTran on the CPU.

    python benchmark.py --config configs/fortitran_small.yaml
    python benchmark.py --checkpoint runs/<name>/best.pt --batch-sizes 1 4 16 64 256

For each batch size, the script does some warm-up forward passes, then
times many forward passes one by one. It reports the latency of one forward
pass (mean, median, 90th and 99th percentile, minimum), the latency per
sample and the throughput. The weights do not change the runtime, so
without a checkpoint the model has random weights.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from fortitran import build_model, build_pilots, load_config


def time_forward_passes(model, input_shape, batch_size, warmup, runs):
    """Latencies in seconds of `runs` forward passes with random input [batch_size, *input_shape]."""
    x = torch.randn(batch_size, *input_shape, dtype=torch.complex64)
    latencies = np.empty(runs)
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        for i in range(runs):
            start = time.perf_counter()
            model(x)
            latencies[i] = time.perf_counter() - start
    return latencies


def summarize(batch_size, latencies):
    ms = latencies * 1e3
    return {
        "batch_size": batch_size,
        "mean_ms": ms.mean(),
        "median_ms": np.median(ms),
        "p90_ms": np.percentile(ms, 90),
        "p99_ms": np.percentile(ms, 99),
        "min_ms": ms.min(),
        "per_sample_ms": ms.mean() / batch_size,
        "throughput_per_s": batch_size / latencies.mean(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fortitran_small.yaml")
    parser.add_argument("--checkpoint", help="load the config and the weights of a trained model")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16, 64, 256])
    parser.add_argument("--warmup", type=int, default=10, help="forward passes before the timing")
    parser.add_argument("--runs", type=int, default=100, help="timed forward passes per batch size")
    parser.add_argument("--num-threads", type=int, help="overrides train.num_threads of the config")
    parser.add_argument("--out", default="results/benchmark.csv")
    args = parser.parse_args()

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        cfg = ckpt["config"]
    else:
        cfg = load_config(args.config)
    num_threads = args.num_threads or cfg["train"]["num_threads"]
    torch.set_num_threads(num_threads)
    torch.manual_seed(0)

    model = build_model(cfg)
    if args.checkpoint:
        model.load_state_dict(ckpt["model"])
    model.eval()
    input_shape = build_pilots(cfg).shape

    num_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
    print(f"Parameters: {num_params:,} ({size_mb:.2f} MB in float32), "
          f"layers: {cfg['model']['num_layers']}, threads: {num_threads}, PyTorch {torch.__version__}")
    print(f"{args.warmup} warm-up and {args.runs} timed forward passes per batch size\n")
    print(f"{'batch':>6} {'mean ms':>9} {'median':>9} {'p90':>9} {'p99':>9} {'min':>9} "
          f"{'ms/sample':>10} {'samples/s':>10}")

    rows = []
    for batch_size in args.batch_sizes:
        row = summarize(batch_size, time_forward_passes(model, input_shape, batch_size, args.warmup, args.runs))
        rows.append(row)
        print(f"{batch_size:>6} {row['mean_ms']:>9.3f} {row['median_ms']:>9.3f} {row['p90_ms']:>9.3f} "
              f"{row['p99_ms']:>9.3f} {row['min_ms']:>9.3f} {row['per_sample_ms']:>10.4f} "
              f"{row['throughput_per_s']:>10.0f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
