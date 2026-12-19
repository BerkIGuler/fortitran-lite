"""Channel data, pilot noise and the LS baseline.

The dataset files hold clean channels only. The noisy LS estimates at the
pilots are made at runtime.

No pilot or data symbols are simulated. In a receiver, a pilot symbol X
gives Y = H X + N and the LS estimate Y / X = H + N / X. For unit-modulus
pilots (for example QPSK), N / X has the same distribution as N. Thus the
code adds the noise to the channel at the pilots directly: LS = H + N.

The SNR is set at the pilots of each sample: the noise variance is the mean
power of the channel at the pilots divided by the SNR.

The metric is the NMSE of the channel estimate. There is no bit error rate.

In this code, "symbols" in the grid and pilot settings are the 14 OFDM
symbols (time slots) of the grid, not modulation symbols.
"""
import numpy as np
import torch


class PilotPattern:
    """Pilot positions on the grid of subcarriers x OFDM symbols."""

    def __init__(self, num_subcarriers=120, num_symbols=14, subcarrier_start=1,
                 subcarrier_step=3, symbols=(2, 11)):
        self.num_subcarriers = num_subcarriers
        self.num_symbols = num_symbols
        self.subcarriers = torch.arange(subcarrier_start, num_subcarriers, subcarrier_step)
        self.symbols = torch.tensor(symbols)

    @property
    def shape(self):
        return len(self.subcarriers), len(self.symbols)

    def take(self, h):
        """[B, 120, 14] -> values at the pilots [B, 40, 2]."""
        return h[:, self.subcarriers][:, :, self.symbols]


def load_channels(path):
    """Load the clean channels of one split as a complex tensor [N, 120, 14]."""
    with np.load(path) as f:
        return torch.from_numpy(f["h"]).to(torch.complex64)


def noisy_pilots(h, pilots, snr_db, generator=None):
    """LS estimates at the pilots for the pilot SNR of each sample (snr_db: [B])."""
    h_p = pilots.take(h)
    pilot_power = h_p.abs().pow(2).mean(dim=(1, 2))
    noise_std = torch.sqrt(pilot_power * 10.0 ** (-snr_db / 10) / 2).view(-1, 1, 1)
    noise = torch.complex(torch.randn(h_p.shape, generator=generator),
                          torch.randn(h_p.shape, generator=generator))
    return h_p + noise_std * noise


def interpolation_matrix(positions, size):
    """Matrix [size, len(positions)] for linear interpolation and extrapolation."""
    positions = positions.tolist()
    a = torch.zeros(size, len(positions))
    for i in range(size):
        k = int(np.clip(np.searchsorted(positions, i) - 1, 0, len(positions) - 2))
        w = (i - positions[k]) / (positions[k + 1] - positions[k])
        a[i, k], a[i, k + 1] = 1 - w, w
    return a


class LSInterpolator:
    """LS baseline: linear interpolation of the pilot estimates in time and frequency."""

    def __init__(self, pilots):
        self.a_freq = interpolation_matrix(pilots.subcarriers, pilots.num_subcarriers).to(torch.complex64)
        self.a_time = interpolation_matrix(pilots.symbols, pilots.num_symbols).to(torch.complex64)

    def __call__(self, h_p):
        """[B, 40, 2] -> [B, 120, 14]"""
        return self.a_freq @ h_p @ self.a_time.T


def nmse(h_hat, h):
    """Mean over the samples of |h_hat - h|^2 / |h|^2."""
    err = (h_hat - h).abs().pow(2).sum(dim=(1, 2))
    return (err / h.abs().pow(2).sum(dim=(1, 2))).mean().item()


def to_db(x):
    return 10 * np.log10(x)
