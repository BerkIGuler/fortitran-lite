"""Build the clean channels of each split from the saved CSIGen paths.

    python scripts/prepare_data.py --splits <dir with train/ val/ test/> --out data

Each split folder is a CSIGen run (channel_tx_*.npz files and metadata.yaml)
that holds only the paths of the channels. For each channel, this script

1. gives the receiver a random velocity: a speed from a uniform range
   (default 0 to 90 m/s) in a random horizontal direction,
2. computes the channel frequency response (CFR) on the OFDM grid with
   csigen.path_data.load_cfr (120 subcarriers at 15 kHz, 14 symbols in a
   1 ms slot),
3. scales the channel to unit average power over the grid.

It writes <out>/<split>.npz with the channels h [N, 120, 14] (complex64)
and some statistics of each channel. The script uses a fixed seed, so the
output is the same on each run.
"""
import argparse
from pathlib import Path

import numpy as np
from csigen.path_data import load_cfr

SPLITS = ("train", "val", "test")
SPEED_OF_LIGHT = 299792458.0


def prepare_split(run_dir, num_subcarriers, subcarrier_spacing, num_symbols, symbol_duration,
                  speed_range, rng):
    channels, stats = [], {"speed_mps": [], "max_doppler_hz": [], "delay_spread_ns": [], "los": []}
    for path in sorted(run_dir.glob("channel_tx_*.npz"), key=lambda p: int(p.stem.split("_")[-1])):
        with np.load(path, allow_pickle=True) as z:
            meta = z["metadata"].item()
        num_channels = int(meta["num_valid_channels"])
        if num_channels == 0:
            continue
        speed = rng.uniform(*speed_range, size=num_channels)
        direction = rng.uniform(0, 2 * np.pi, size=num_channels)
        velocity = np.stack([speed * np.cos(direction), speed * np.sin(direction), np.zeros(num_channels)], axis=1)

        h = load_cfr(path, num_subcarriers=num_subcarriers, num_ofdm_symbols=num_symbols,
                     subcarrier_spacing=subcarrier_spacing, symbol_duration=symbol_duration,
                     rx_velocities=velocity)
        # [rx, rx_ant, tx, tx_ant, symbol, subcarrier] -> [rx, subcarrier, symbol] for one antenna pair
        h = h[:, 0, 0, 0].transpose(0, 2, 1)
        h = h / np.sqrt(np.mean(np.abs(h) ** 2, axis=(1, 2), keepdims=True))
        channels.append(h.astype(np.complex64))

        wavelength = SPEED_OF_LIGHT / float(meta["cfr_params"]["carrier_frequency"])
        stats["speed_mps"].append(speed)
        stats["max_doppler_hz"].append(speed / wavelength)
        stats["delay_spread_ns"].append(np.asarray(meta["path_stats"]["delay_spread_s"]) * 1e9)
        stats["los"].append(np.asarray(meta["los_binary"]).reshape(-1))
    return np.concatenate(channels), {k: np.concatenate(v).astype(np.float32) for k, v in stats.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, required=True, help="folder with the train/, val/ and test/ runs")
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--num-subcarriers", type=int, default=120)
    parser.add_argument("--subcarrier-spacing", type=float, default=15e3)
    parser.add_argument("--num-symbols", type=int, default=14)
    parser.add_argument("--symbol-duration", type=float, default=1e-3 / 14,
                        help="OFDM symbol duration with the cyclic prefix in s (default: 14 symbols in 1 ms)")
    parser.add_argument("--speed", type=float, nargs=2, default=[0.0, 90.0], help="RX speed range in m/s")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for i, split in enumerate(SPLITS):
        rng = np.random.default_rng([args.seed, i])
        h, stats = prepare_split(args.splits / split, args.num_subcarriers, args.subcarrier_spacing,
                                 args.num_symbols, args.symbol_duration, args.speed, rng)
        if not np.all(np.isfinite(h)):
            raise ValueError(f"{split}: the channels hold values that are not finite")
        np.savez(args.out / f"{split}.npz", h=h, **stats)
        ds, dop = stats["delay_spread_ns"], stats["max_doppler_hz"]
        print(f"{split}: {len(h)} channels, delay spread median {np.median(ds):.0f} ns "
              f"(90th percentile {np.percentile(ds, 90):.0f} ns), max Doppler up to {dop.max():.0f} Hz, "
              f"LoS {stats['los'].mean():.0%}")


if __name__ == "__main__":
    main()
