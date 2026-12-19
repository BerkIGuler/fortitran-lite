"""Tests of the model, the pilot noise and the LS baseline.

The tests that compare with the original AdaFortiTran code need a clone of
https://github.com/BerkIGuler/AdaFortiTran. Give its path in the environment
variable ADAFORTITRAN_DIR, or these tests are skipped.
"""
import os
import sys

import pytest
import torch

from fortitran import build_model, build_pilots, load_config
from fortitran.data import LSInterpolator, noisy_pilots

CONFIG = load_config("configs/fortitran_small.yaml")
ORIGINAL_DIR = os.environ.get("ADAFORTITRAN_DIR")


def config_with_layers(num_layers):
    cfg = {k: dict(v) for k, v in CONFIG.items()}
    cfg["model"]["num_layers"] = num_layers
    return cfg


def original_fortitran(cfg):
    sys.path.insert(0, ORIGINAL_DIR)
    from src.config.schemas import ModelConfig, SystemConfig
    from src.models.fortitran import FortiTranEstimator
    pilots = build_pilots(cfg)
    system = SystemConfig(
        ofdm={"num_scs": cfg["grid"]["num_subcarriers"], "num_symbols": cfg["grid"]["num_symbols"]},
        pilot={"num_scs": pilots.shape[0], "num_symbols": pilots.shape[1]})
    model = ModelConfig(model_type="fortitran", pos_encoding_type="learnable", **cfg["model"])
    return FortiTranEstimator(system, model, device="cpu")


@pytest.mark.skipif(not ORIGINAL_DIR, reason="ADAFORTITRAN_DIR is not set")
@pytest.mark.parametrize("num_layers", [1, 3, 6])
def test_same_seed_gives_same_weights_as_original(num_layers):
    cfg = config_with_layers(num_layers)
    torch.manual_seed(0)
    ours = build_model(cfg).state_dict()
    torch.manual_seed(0)
    theirs = original_fortitran(cfg).state_dict()
    assert ours.keys() == theirs.keys()
    for key in ours:
        assert torch.equal(ours[key], theirs[key]), key


@pytest.mark.skipif(not ORIGINAL_DIR, reason="ADAFORTITRAN_DIR is not set")
@pytest.mark.parametrize("num_layers", [1, 3, 6])
def test_same_weights_give_same_output_as_original(num_layers):
    cfg = config_with_layers(num_layers)
    torch.manual_seed(1)
    theirs = original_fortitran(cfg).eval()
    ours = build_model(cfg).eval()
    ours.load_state_dict(theirs.state_dict())
    x = torch.randn(8, *build_pilots(cfg).shape, dtype=torch.complex64)
    with torch.no_grad():
        assert torch.equal(ours(x), theirs(x))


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
