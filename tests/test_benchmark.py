import numpy as np
import pytest

from benchmark import summarize, time_forward_passes
from fortitran import build_model, build_pilots, load_config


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
