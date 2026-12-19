import sys

import numpy as np
import pytest

from benchmark import STAGES, count_flops, peak_memory, summarize, time_forward_passes, time_stages
from fortitran import build_model, build_pilots, load_config


def test_count_flops_matches_a_count_by_hand():
    # Default model, one sample, real and imaginary pass (x2), 2 FLOPs per MAC (x2)
    cfg = load_config("configs/fortitran_small.yaml")
    model = build_model(cfg).eval()
    flops = count_flops(model, build_pilots(cfg).shape)
    conv_block = (1 * 8 + 8 * 32 + 32 * 8 + 8 * 1) * 9 * 120 * 14 * 2 * 2
    tokens, d, patch = 280, 32, 6
    transformer = (4 * d * d * tokens + 2 * tokens * tokens * d + 2 * d * 2 * d * tokens) * 2 * 2
    assert flops["initial_enhancer"] == conv_block
    assert flops["final_refiner"] == conv_block
    assert flops["pilot_upsampler"] == 80 * 1680 * 2 * 2
    assert flops["transformer_encoder.transformer"] == transformer
    assert flops["transformer_encoder.linear_1"] == patch * d * tokens * 2 * 2
    assert flops["total"] == pytest.approx(94.08e6)
    assert flops["other"] == 0
    assert not model.training


@pytest.mark.skipif(sys.platform == "win32", reason="no memory measurement on Windows")
def test_peak_memory_returns_before_and_after():
    cfg = load_config("configs/fortitran_small.yaml")
    before, after = peak_memory(cfg, batch_size=2, num_threads=1, runs=1)
    assert 0 < before <= after


def test_stages_are_submodules_of_the_model():
    model = build_model(load_config("configs/fortitran_small.yaml"))
    for name, _ in STAGES:
        model.get_submodule(name)


def test_time_stages_adds_up_to_the_total_and_removes_its_hooks():
    cfg = load_config("configs/fortitran_small.yaml")
    model = build_model(cfg).eval()
    ms = time_stages(model, build_pilots(cfg).shape, batch_size=2, warmup=1, runs=3)
    assert all(ms[name] > 0 for name, _ in STAGES)
    assert sum(ms[name] for name, _ in STAGES) + ms["other"] == pytest.approx(ms["total"])
    assert all(not model.get_submodule(name)._forward_hooks for name, _ in STAGES)


def test_time_forward_passes_gives_one_latency_per_run():
    cfg = load_config("configs/fortitran_small.yaml")
    model = build_model(cfg).eval()
    latencies = time_forward_passes(model, build_pilots(cfg).shape, batch_size=2, warmup=1, runs=3)
    assert latencies.shape == (3,)
    assert np.all(latencies > 0)


def test_summarize():
    row = summarize(4, np.array([0.001, 0.002, 0.003]))
    assert row["mean_ms"] == pytest.approx(2.0)
    assert row["median_ms"] == pytest.approx(2.0)
    assert row["min_ms"] == pytest.approx(1.0)
    assert row["per_sample_ms"] == pytest.approx(0.5)
    assert row["throughput_per_s"] == pytest.approx(2000.0)
