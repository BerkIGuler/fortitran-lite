"""Tests of the model, the pilot noise and the LS and LMMSE baselines."""
import pytest
import torch

from fortitran import build_model, build_pilots, load_config
from fortitran.data import LMMSEEstimator, LSInterpolator, nmse, noise_variance, noisy_pilots


def gaussian_channels(n, rank, seed):
    """Zero-mean complex Gaussian channels [n, 120, 14] with a fixed covariance of the given rank."""
    g = torch.Generator().manual_seed(0)
    a = torch.complex(torch.randn(120 * 14, rank, generator=g), torch.randn(120 * 14, rank, generator=g))
    g = torch.Generator().manual_seed(seed)
    z = torch.complex(torch.randn(rank, n, generator=g), torch.randn(rank, n, generator=g)) / 2 ** 0.5
    return (a @ z / rank ** 0.5).T.reshape(n, 120, 14), a / rank ** 0.5


def test_lmmse_matches_the_theory_for_gaussian_channels():
    pilots = build_pilots(CONFIG)
    h_train, a = gaussian_channels(20000, rank=30, seed=1)
    h_test, _ = gaussian_channels(2000, rank=30, seed=2)
    noise_var = torch.full((2000,), 0.5)
    g = torch.Generator().manual_seed(3)
    noise = torch.complex(torch.randn(2000, 40, 2, generator=g), torch.randn(2000, 40, 2, generator=g))
    y_p = pilots.take(h_test) + (0.5 / 2) ** 0.5 * noise
    h_hat = LMMSEEstimator(h_train, pilots)(y_p, noise_var)

    # Theory: error covariance C - C_hp (C_pp + noise_var I)^-1 C_ph, with C = A A^H
    c = (a @ a.conj().T).to(torch.complex128)
    idx = (pilots.subcarriers.view(-1, 1) * 14 + pilots.symbols.view(1, -1)).reshape(-1)
    c_hp, c_pp = c[:, idx], c[idx][:, idx]
    error = c - c_hp @ torch.linalg.solve(c_pp + 0.5 * torch.eye(80), c_hp.conj().T)
    theory = (torch.trace(error) / torch.trace(c)).real.item()
    mse = ((h_hat - h_test).abs().pow(2).sum() / h_test.abs().pow(2).sum()).item()
    assert mse == pytest.approx(theory, rel=0.02)  # measured gap: about 0.3%, from the finite test set


def test_lmmse_is_almost_exact_without_noise_for_low_rank_channels():
    pilots = build_pilots(CONFIG)
    h_train, _ = gaussian_channels(2000, rank=10, seed=1)
    h_test, _ = gaussian_channels(100, rank=10, seed=2)
    h_hat = LMMSEEstimator(h_train, pilots)(pilots.take(h_test), torch.full((100,), 1e-9))
    assert nmse(h_hat, h_test) < 1e-6


def test_noise_variance_matches_noisy_pilots():
    pilots = build_pilots(CONFIG)
    h, _ = gaussian_channels(4000, rank=30, seed=1)
    snr = torch.full((4000,), 10.0)
    noise = noisy_pilots(h, pilots, snr, generator=torch.Generator().manual_seed(0)) - pilots.take(h)
    measured = noise.abs().pow(2).mean(dim=(1, 2))
    assert measured.mean().item() == pytest.approx(noise_variance(h, pilots, snr).mean().item(), rel=0.02)

CONFIG = load_config("configs/fortitran_small.yaml")


def test_output_shape():
    model = build_model(CONFIG).eval()
    x = torch.randn(4, *build_pilots(CONFIG).shape, dtype=torch.complex64)
    assert model(x).shape == (4, 120, 14)


def test_tran_has_no_conv_blocks():
    tran = build_model(load_config("configs/tran_small.yaml")).eval()
    fortitran = build_model(CONFIG)
    assert not any(isinstance(m, torch.nn.Conv2d) for m in tran.modules())
    conv_params = sum(p.numel() for m in fortitran.modules() if isinstance(m, torch.nn.Conv2d)
                      for p in m.parameters())
    assert (sum(p.numel() for p in tran.parameters())
            == sum(p.numel() for p in fortitran.parameters()) - conv_params)
    x = torch.randn(4, *build_pilots(CONFIG).shape, dtype=torch.complex64)
    assert tran(x).shape == (4, 120, 14)


def test_pilot_pattern_of_the_paper():
    pilots = build_pilots(CONFIG)
    assert pilots.shape == (40, 2)
    assert pilots.subcarriers[0] == 1 and pilots.subcarriers[-1] == 118
    assert pilots.symbols.tolist() == [2, 11]


def test_noise_variance_is_pilot_power_over_snr():
    # Pilot power 1 in the first half of the samples and 4 in the second half
    pilots = build_pilots(CONFIG)
    h = torch.ones(2000, 120, 14, dtype=torch.complex64)
    h[1000:] *= 2
    g = torch.Generator().manual_seed(0)
    noise = noisy_pilots(h, pilots, torch.full((2000,), 10.0), generator=g) - pilots.take(h)
    assert noise[:1000].abs().pow(2).mean().item() == pytest.approx(0.1, rel=0.03)
    assert noise[1000:].abs().pow(2).mean().item() == pytest.approx(0.4, rel=0.03)


def test_ls_interpolation_is_exact_for_a_plane():
    # Linear interpolation and extrapolation reproduce a function that is linear in both axes
    pilots = build_pilots(CONFIG)
    k = torch.arange(120).view(-1, 1).to(torch.complex64)
    n = torch.arange(14).view(1, -1).to(torch.complex64)
    h = (0.5 + 0.01j * k - 0.03 * n + 0.002 * k * n).unsqueeze(0)
    h_hat = LSInterpolator(pilots)(pilots.take(h))
    assert torch.allclose(h_hat, h, atol=1e-5)
