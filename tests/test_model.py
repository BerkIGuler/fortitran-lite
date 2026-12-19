"""Tests of the model, the pilot noise and the LS baseline."""
import pytest
import torch

from fortitran import build_model, build_pilots, load_config
from fortitran.data import LSInterpolator, noisy_pilots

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
