"""Inference latency, throughput, time per stage, compute and memory of FortiTran on the CPU.

    python benchmark.py --config configs/fortitran_small.yaml
    python benchmark.py --checkpoint runs/<name>/best.pt --batch-sizes 1 4 16 64 256 --num-threads 1 4

The weights do not change the runtime, so without a checkpoint the model has
random weights. For each number of CPU threads (default 1 and 4, reported
separately) and each batch size, the script reports:

- Latency: after some warm-up forward passes, it times many forward passes
  one by one, and reports the latency of one pass (mean, median, 90th and
  99th percentile, minimum), the latency per sample, the throughput and the
  achieved GFLOP/s.
- Time per stage (see STAGES): it times the stages with forward hooks, in
  separate forward passes, because the hooks add a small overhead. The model
  runs each stage two times per forward pass, for the real part and for the
  imaginary part, and the time of a stage includes both. "other" is the rest
  of the forward pass: reshapes, the residual addition and the complex output.
- Compute: the FLOPs per sample of the matrix products, attention and
  convolutions, from torch.utils.flop_counter (one multiply-accumulate (MAC)
  is 2 FLOPs). Element-wise operations (activations, softmax, layer norm,
  bias) are not counted.
- Memory: the size of the weights, and how much the peak resident memory of
  a new process grows during the forward passes (activations, temporary
  buffers and the memory that the allocator keeps). This is an estimate.
"""
import argparse
import csv
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from fortitran import build_model, build_pilots, load_config

# Submodules of FortiTran in the order of the forward pass, with a label
STAGES = [
    ("pilot_upsampler", "pilot upsampler (linear)"),
    ("initial_enhancer", "conv block A"),
    ("to_patches", "patches (unfold)"),
    ("transformer_encoder.linear_1", "encoder linear in"),
    ("transformer_encoder.positional_encoding", "positional encoding"),
    ("transformer_encoder.transformer", "transformer layers"),
    ("transformer_encoder.linear_2", "encoder linear out"),
    ("from_patches", "patches back (fold)"),
    ("final_refiner", "conv block B"),
]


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


class StageTimer:
    """Adds up the time spent in some submodules of a model, with forward hooks."""

    def __init__(self, model, names):
        self.seconds = dict.fromkeys(names, 0.0)
        self._start = {}
        self._handles = []
        for name in names:
            module = model.get_submodule(name)
            self._handles.append(module.register_forward_pre_hook(self._pre_hook(name)))
            self._handles.append(module.register_forward_hook(self._post_hook(name)))

    def _pre_hook(self, name):
        def hook(module, inputs):
            self._start[name] = time.perf_counter()
        return hook

    def _post_hook(self, name):
        def hook(module, inputs, output):
            self.seconds[name] += time.perf_counter() - self._start[name]
        return hook

    def remove(self):
        for handle in self._handles:
            handle.remove()


def time_stages(model, input_shape, batch_size, warmup, runs):
    """Mean time in ms per forward pass of each stage, of "other" and of the whole pass."""
    time_forward_passes(model, input_shape, batch_size, warmup, 1)
    timer = StageTimer(model, [name for name, _ in STAGES])
    try:
        total = time_forward_passes(model, input_shape, batch_size, 0, runs).sum()
    finally:
        timer.remove()
    ms = {name: 1e3 * seconds / runs for name, seconds in timer.seconds.items()}
    ms["total"] = 1e3 * total / runs
    ms["other"] = ms["total"] - sum(ms[name] for name, _ in STAGES)
    return ms


def count_flops(model, input_shape):
    """FLOPs per sample of each stage, of "other" and of the whole forward pass.

    In eval mode, PyTorch runs the transformer layers with a fused kernel that
    the FLOP counter does not count. Thus the count runs in train mode without
    gradients, which does the same computation with separate operations.
    """
    was_training = model.training
    model.train()
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(torch.randn(1, *input_shape, dtype=torch.complex64))
    finally:
        model.train(was_training)
    counts = counter.get_flop_counts()
    root = type(model).__name__
    flops = {name: sum(counts.get(f"{root}.{name}", {}).values()) for name, _ in STAGES}
    flops["total"] = counter.get_total_flops()
    flops["other"] = flops["total"] - sum(flops[name] for name, _ in STAGES)
    return flops


def _max_rss_mb():
    import resource
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return max_rss / 2**20 if sys.platform == "darwin" else max_rss / 2**10  # bytes on macOS, KiB on Linux


def _peak_rss_child(cfg, batch_size, num_threads, runs):
    torch.set_num_threads(num_threads)
    model = build_model(cfg).eval()
    x = torch.randn(batch_size, *build_pilots(cfg).shape, dtype=torch.complex64)
    before = _max_rss_mb()
    with torch.inference_mode():
        for _ in range(runs):
            model(x)
    return before, _max_rss_mb()


def peak_memory(cfg, batch_size, num_threads, runs=3):
    """Peak resident memory in MB of a new process before and after `runs` forward passes.

    Gives NaN on Windows, which does not have the module resource.
    """
    if sys.platform == "win32":
        return float("nan"), float("nan")
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply(_peak_rss_child, (cfg, batch_size, num_threads, runs))


def summarize(batch_size, latencies, flops_per_sample=0):
    ms = latencies * 1e3
    throughput = batch_size / latencies.mean()
    return {
        "batch_size": batch_size,
        "mean_ms": ms.mean(),
        "median_ms": np.median(ms),
        "p90_ms": np.percentile(ms, 90),
        "p99_ms": np.percentile(ms, 99),
        "min_ms": ms.min(),
        "per_sample_ms": ms.mean() / batch_size,
        "throughput_per_s": throughput,
        "gflops_per_s": flops_per_sample * throughput / 1e9,
    }


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark_threads(model, cfg, input_shape, flops, num_threads, batch_sizes, warmup, runs):
    """Print and return the latency rows and the stage rows for one number of CPU threads."""
    torch.set_num_threads(num_threads)
    print(f"\n=== {num_threads} thread{'s' if num_threads > 1 else ''} ===\n")
    print(f"{'batch':>6} {'mean ms':>9} {'median':>9} {'p90':>9} {'p99':>9} {'min':>9} "
          f"{'ms/sample':>10} {'samples/s':>10} {'GFLOP/s':>8} {'mem MB':>7}")

    rows, stage_ms = [], {}
    for batch_size in batch_sizes:
        row = {"threads": num_threads}
        row.update(summarize(batch_size, time_forward_passes(model, input_shape, batch_size, warmup, runs),
                             flops["total"]))
        before, peak = peak_memory(cfg, batch_size, num_threads)
        row["peak_rss_increase_mb"] = peak - before
        rows.append(row)
        print(f"{batch_size:>6} {row['mean_ms']:>9.3f} {row['median_ms']:>9.3f} {row['p90_ms']:>9.3f} "
              f"{row['p99_ms']:>9.3f} {row['min_ms']:>9.3f} {row['per_sample_ms']:>10.4f} "
              f"{row['throughput_per_s']:>10.0f} {row['gflops_per_s']:>8.1f} {peak - before:>7.1f}")
        stage_ms[batch_size] = time_stages(model, input_shape, batch_size, warmup, runs)
    if np.isnan(before):
        print("mem MB: not measured on Windows")
    else:
        print(f"mem MB: growth of the peak resident memory of a new process during the forward passes "
              f"(the process itself uses about {before:.0f} MB)")

    print("\nTime per stage in ms per forward pass (share of the forward pass with the hooks)")
    print(f"{'stage':<26}{'MFLOP/sample':>14}" + "".join(f"{f'batch {b}':>18}" for b in batch_sizes))
    stage_rows = []
    for name, label in STAGES + [("other", "other"), ("total", "total")]:
        mflops = flops[name] / 1e6
        cells = ""
        for b in batch_sizes:
            ms, share = stage_ms[b][name], 100 * stage_ms[b][name] / stage_ms[b]["total"]
            cells += f"{ms:>11.3f} ({share:3.0f}%)"
            stage_rows.append({"threads": num_threads, "batch_size": b, "stage": label,
                               "mflops_per_sample": mflops, "ms": ms, "percent": share})
        print(f"{label:<26}{mflops:>8.2f} ({100 * flops[name] / flops['total']:3.0f}%)" + cells)
    return rows, stage_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fortitran_small.yaml")
    parser.add_argument("--checkpoint", help="load the config and the weights of a trained model")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16, 64, 256])
    parser.add_argument("--num-threads", type=int, nargs="+", default=[1, 4],
                        help="numbers of CPU threads, each one benchmarked separately")
    parser.add_argument("--warmup", type=int, default=10, help="forward passes before the timing")
    parser.add_argument("--runs", type=int, default=100, help="timed forward passes per batch size")
    parser.add_argument("--out", default="results/benchmark.csv",
                        help="latency CSV; the stage results go to <name>_stages.csv next to it")
    args = parser.parse_args()

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        cfg = ckpt["config"]
    else:
        cfg = load_config(args.config)
    torch.manual_seed(0)

    model = build_model(cfg)
    if args.checkpoint:
        model.load_state_dict(ckpt["model"])
    model.eval()
    input_shape = build_pilots(cfg).shape

    num_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
    flops = count_flops(model, input_shape)
    print(f"Parameters: {num_params:,} ({size_mb:.2f} MB in float32), "
          f"layers: {cfg['model']['num_layers']}, PyTorch {torch.__version__}")
    print(f"Compute per sample: {flops['total'] / 1e6:.2f} MFLOPs = {flops['total'] / 2e6:.2f} M MACs "
          f"(matrix products, attention and convolutions)")
    print(f"{args.warmup} warm-up and {args.runs} timed forward passes per batch size")

    rows, stage_rows = [], []
    for num_threads in args.num_threads:
        r, s = benchmark_threads(model, cfg, input_shape, flops, num_threads, args.batch_sizes,
                                 args.warmup, args.runs)
        rows += r
        stage_rows += s

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, rows)
    write_csv(out.with_name(f"{out.stem}_stages.csv"), stage_rows)
    print(f"\nSaved to {out} and {out.with_name(f'{out.stem}_stages.csv')}")


if __name__ == "__main__":
    main()
