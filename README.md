# FortiTran Lite

A small, CPU-friendly version of FortiTran, the OFDM channel estimator of
[AdaFortiTran](https://arxiv.org/abs/2505.09076) without the
channel-adaptation module. The model gets the noisy least-squares (LS)
estimates at the pilots and estimates the channel on the full OFDM grid.

The model code is a simplified copy of
[AdaFortiTran](https://github.com/BerkIGuler/AdaFortiTran). It has the same
parameter names and the same order of construction as `FortiTranEstimator`
of that repository. Thus FortiTran checkpoints of the two codes are
interchangeable, and the same seed gives the same initial weights. The
repository also has Tran, a variant without the conv blocks (see below).

## System

| Parameter | Value |
|---|---|
| Subcarriers | 120 (10 resource blocks), 15 kHz spacing |
| OFDM symbols | 14 (one 1 ms slot) |
| Pilots | QPSK, every 3rd subcarrier (1, 4, ..., 118), symbols 2 and 11 (0-based) |
| Channels | Ray-traced with [CSIGen](https://github.com/BerkIGuler/CSIGen) in a part of Boston at 3.5 GHz, SISO |
| RX speed | 0 to 90 m/s, random direction (maximum Doppler up to about 1 kHz) |
| SNR at the pilots | Training: uniform from 0 to 25 dB, test: 0 to 25 dB in steps of 2.5 dB |

The training, validation and test sets use the same speed range.

The dataset files hold only clean channels, each scaled to unit average
power. The training and evaluation scripts add the noise at runtime.

No pilot or data symbols are simulated. With a pilot symbol X, the LS
estimate is Y/X = H + N/X. For unit-modulus pilots (for example QPSK), N/X
has the same distribution as N, so the code adds complex Gaussian noise to
the channel at the pilots directly. The SNR is set at the pilots of each
sample: the noise variance is the mean channel power at the pilots divided
by the SNR. The metric is the NMSE of the channel estimate, not a bit error
rate (see `fortitran/data.py`).

In the settings, "symbols" are the 14 OFDM symbols (time slots) of the grid,
not modulation symbols.

## Setup

Use Python 3.12 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# On Linux or Windows, first install the CPU-only PyTorch build (a smaller download):
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Data

The repository holds the dataset as CSIGen path files in `data/splits/`
(7 MB, see `data/README.md`). Build the channels from them:

```bash
python scripts/prepare_data.py
```

This takes a few seconds and writes `data/train.npz`, `data/val.npz` and
`data/test.npz` (about 140 MB in total, not in git). The training,
validation and test users are in different areas of the scene.

## Train and evaluate

```bash
python train.py --config configs/fortitran_small.yaml
python evaluate.py --checkpoint runs/<run name>/best.pt
```

`train.py` writes `runs/<run name>/` with the config, the best checkpoint,
the loss history and a plot of the training and validation loss.
`evaluate.py` writes the test NMSE of the model and of two baselines for
each SNR, as a CSV file and a plot. All methods get the same noisy pilots.

- **LS + bilinear interpolation.** The LS estimates at the pilots are
  interpolated linearly across the two pilot symbols and across the pilot
  subcarriers, with linear extrapolation outside the pilots.
- **LMMSE.** The linear MMSE estimate of the full grid from the noisy
  pilots, `mu + C_hp (C_pp + noise_var I)^-1 (y_p - mu_p)`. The mean and
  the covariances come from the training channels, and the noise variance
  of each sample is known.

All settings are in `configs/fortitran_small.yaml`. Set `num_threads` to the
number of CPU cores that PyTorch can use.

### Reference results

With the default config (1 transformer layer, 171k parameters, 4 CPU
threads), an epoch takes about 25 s on a recent laptop CPU. Training stops
early after about 60 epochs (about 25 minutes). Test NMSE with training
seed 1:

| SNR at the pilots (dB) | FortiTran NMSE (dB) | LS + bilinear interpolation NMSE (dB) | LMMSE NMSE (dB) |
|---|---|---|---|
| 0.0 | -8.6 | -1.4 | -8.3 |
| 2.5 | -10.2 | -3.6 | -9.4 |
| 5.0 | -11.4 | -5.6 | -10.3 |
| 7.5 | -12.2 | -7.4 | -11.1 |
| 10.0 | -12.7 | -8.8 | -11.6 |
| 12.5 | -13.0 | -9.8 | -12.0 |
| 15.0 | -13.2 | -10.6 | -12.2 |
| 17.5 | -13.3 | -11.0 | -12.4 |
| 20.0 | -13.4 | -11.3 | -12.5 |
| 22.5 | -13.4 | -11.5 | -12.5 |
| 25.0 | -13.4 | -11.6 | -12.5 |

At high SNR, the fast users set the floor of all methods. The pilots are 9
symbols apart, which is too far for a Doppler shift above about 700 Hz.
LMMSE uses one covariance for all users, speeds and positions, so it cannot
adapt to the channel of each user.

### Tran: FortiTran without the conv blocks

`configs/tran_small.yaml` removes the two conv blocks (`conv_blocks:
false`). The transformer then gets the patches of the upsampled grid, and
the output is the upsampled grid plus the folded transformer output. All
other settings are the same as in `configs/fortitran_small.yaml`.

```bash
python train.py --config configs/tran_small.yaml
```

| | FortiTran | Tran |
|---|---|---|
| Parameters | 171,032 | 161,430 |
| MFLOPs per sample | 94.1 | 30.2 |
| Training time per epoch (4 threads) | 24 s | 6 s |
| Best epoch (seeds 1, 2, 3) | 47, 43, 59 | 84, 71, 77 |
| Inference latency, batch 1, 1 thread | 2.1 ms | 0.85 ms |
| Inference latency, batch 1, 4 threads | 1.4 ms | 0.58 ms |
| Memory growth, batch 256 | 816 MB | 409 MB |

Test NMSE in dB, mean over 3 training seeds (1, 2, 3), with the lowest and
the highest value of the seeds. Only the training seed changes. The
validation and test noise is the same for all runs.

| SNR at the pilots (dB) | FortiTran | Tran | Tran minus FortiTran |
|---|---|---|---|
| 0.0 | -8.63 (-8.65, -8.62) | -8.30 (-8.40, -8.24) | +0.33 |
| 2.5 | -10.25 (-10.30, -10.21) | -9.88 (-9.99, -9.80) | +0.37 |
| 5.0 | -11.40 (-11.46, -11.36) | -11.17 (-11.22, -11.12) | +0.23 |
| 7.5 | -12.17 (-12.19, -12.15) | -12.05 (-12.11, -11.97) | +0.12 |
| 10.0 | -12.70 (-12.73, -12.66) | -12.68 (-12.79, -12.59) | +0.02 |
| 12.5 | -13.04 (-13.06, -13.00) | -13.06 (-13.19, -12.96) | -0.02 |
| 15.0 | -13.21 (-13.24, -13.18) | -13.31 (-13.47, -13.22) | -0.09 |
| 17.5 | -13.31 (-13.34, -13.28) | -13.43 (-13.62, -13.32) | -0.12 |
| 20.0 | -13.38 (-13.41, -13.35) | -13.52 (-13.70, -13.41) | -0.13 |
| 22.5 | -13.42 (-13.44, -13.39) | -13.55 (-13.74, -13.45) | -0.13 |
| 25.0 | -13.44 (-13.48, -13.40) | -13.58 (-13.78, -13.47) | -0.14 |

Below 7.5 dB, Tran is worse than FortiTran for every seed (0.2 to 0.4 dB in
the mean). From 10 dB up, the two models are about equal: the mean of Tran
is up to 0.14 dB better, but its seeds vary by up to 0.37 dB. FortiTran
varies by at most 0.1 dB over the seeds.

## Inference speed, compute and memory

```bash
python benchmark.py --checkpoint runs/<run name>/best.pt --batch-sizes 1 4 16 64 256 --num-threads 1 4
```

For each number of CPU threads (reported separately) and each batch size,
`benchmark.py` reports:

- **Latency.** After 10 warm-up forward passes, it times 100 forward passes
  one by one: latency of one pass (mean, median, 90th and 99th percentile,
  minimum), latency per sample, throughput and achieved GFLOP/s.
- **Time per stage.** It times each stage of the model with forward hooks,
  in separate forward passes.
- **Compute.** FLOPs per sample of each stage (matrix products, attention
  and convolutions; one MAC is 2 FLOPs). Element-wise operations are not
  counted.
- **Memory.** How much the peak resident memory of a new process grows
  during the forward passes. This is an estimate.

It writes `results/benchmark.csv` and `results/benchmark_stages.csv`. On
Windows, it does not measure the memory.
Without `--checkpoint`, the model of `--config` has random weights, which
gives the same runtime.

Reference values for the default model (171k parameters, 0.65 MB in
float32, 94.1 MFLOPs = 47.0 M MACs per sample) on a recent laptop CPU:

| Batch size | Latency, 1 thread (ms) | Samples/s | GFLOP/s | Latency, 4 threads (ms) | Samples/s | GFLOP/s | Memory growth (MB) |
|---|---|---|---|---|---|---|---|
| 1 | 2.1 | 470 | 44 | 1.4 | 720 | 68 | 5 |
| 4 | 7.7 | 520 | 49 | 3.8 | 1,060 | 100 | 14 |
| 16 | 31.8 | 500 | 47 | 12.5 | 1,280 | 120 | 51 |
| 64 | 129.8 | 490 | 46 | 59.3 | 1,080 | 102 | 204 |
| 256 | 522.1 | 490 | 46 | 215.3 | 1,190 | 112 | 816 |

Compute and time per stage (share of the forward pass, batch size 1):

| Stage | MFLOPs per sample | Time, 1 thread | Time, 4 threads |
|---|---|---|---|
| Pilot upsampler (linear) | 0.5 (1%) | 1% | 1% |
| Conv block A | 31.9 (34%) | 30% | 28% |
| Transformer layers | 29.3 (31%) | 35% | 34% |
| Conv block B | 31.9 (34%) | 30% | 28% |
| Other stages and operations | 0.4 (0%) | 4% | 9% |

The memory grows by about 3 MB per sample. An estimate from the tensor
sizes says that most of it is the temporary (im2col) buffers of the
convolutions: about 1.9 MB per sample for the 32-to-8 channel convolution
alone.

## Reproducibility

All random choices use fixed seeds:

| Random choice | Seed |
|---|---|
| RX velocities in `scripts/prepare_data.py` | `--seed` of the script (default 1) |
| Initial weights, order of the training data and training noise | `train.seed` of the config, or `--seed` of `train.py` |
| Noise of the validation set | `train.val_seed` of the config |
| Noise of the test set | `test.seed` of the config, plus the index of each SNR |

Each run folder `runs/<run name>/` keeps the config that the run used
(`config.yaml`, with the seed), the loss history (`history.csv`), the best
checkpoint (`best.pt`) and the test results (`nmse_vs_snr.csv` and
`nmse_vs_snr.png`).

The results in this README come from these commands:

```bash
python scripts/prepare_data.py

# FortiTran and Tran, training seeds 1, 2 and 3
for model in fortitran tran; do
  for seed in 1 2 3; do
    python train.py --config configs/${model}_small.yaml --seed $seed --name ${model}_seed$seed
    python evaluate.py --checkpoint runs/${model}_seed$seed/best.pt
  done
done

# Inference speed, compute and memory
python benchmark.py --checkpoint runs/fortitran_seed1/best.pt
python benchmark.py --checkpoint runs/tran_seed1/best.pt
```

The table in "Reference results" is `runs/fortitran_seed1/nmse_vs_snr.csv`.
The three-seed table in the Tran section is the mean, the minimum and the
maximum of the three runs of each model:

```bash
python - <<'EOF'
import numpy as np
for model in ["fortitran", "tran"]:
    nmse = np.stack([np.loadtxt(f"runs/{model}_seed{s}/nmse_vs_snr.csv", delimiter=",", skiprows=1)[:, 1]
                     for s in (1, 2, 3)])
    print(model, "mean", nmse.mean(0).round(2), "min", nmse.min(0).round(2), "max", nmse.max(0).round(2))
EOF
```

What repeats exactly:

- `prepare_data.py` gives the same channels bit for bit on each run.
- On the same machine, with the same package versions and the same
  `num_threads`, a training run with the same seed gives the same weights
  and losses bit for bit, and thus the same test NMSE.
- On another CPU, with other package versions or with another number of
  threads, the floating-point rounding can change, and the numbers can
  differ a little. Compare such differences with the variation between the
  seeds in the Tran section.
- The FLOP and parameter counts of `benchmark.py` are exact. Its times and
  the memory growth depend on the CPU and on the other load of the machine.

The results in this README use Python 3.12, PyTorch 2.16.0, NumPy 2.5.5
and the CSIGen commit in `requirements.txt`.

## Tests

```bash
pytest
```

## Layout

```
fortitran/model.py      FortiTran model (and Tran, with conv_blocks: false)
fortitran/data.py       pilots, runtime noise, LS and LMMSE baselines, NMSE
configs/                settings of the system, the model and the training
                        (fortitran_small.yaml, and tran_small.yaml without conv blocks)
data/                   dataset: CSIGen path files of the splits (see data/README.md)
scripts/prepare_data.py channels from the saved CSIGen paths
train.py, evaluate.py   training and test
benchmark.py            inference latency, throughput, time per stage, FLOPs and memory on the CPU
tests/                  tests
```

## Citation

```bibtex
@inproceedings{GulJaf2025,
  author={Guler, Berkay and Jafarkhani, Hamid},
  booktitle={ICC 2025 - IEEE International Conference on Communications},
  title={AdaFortiTran: An Adaptive Transformer Model for Robust OFDM Channel Estimation},
  year={2025},
  pages={3797-3802},
  doi={10.1109/ICC52391.2025.11160810}}
```
