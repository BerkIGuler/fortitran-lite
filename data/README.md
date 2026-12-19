# Boston SISO channel dataset (CSIGen, 3.5 GHz)

Ray-traced SISO channels for OFDM channel estimation, made with
[CSIGen](https://github.com/BerkIGuler/CSIGen). The files hold the paths of
each channel only (7 MB in total).

You only need `python scripts/prepare_data.py`. The generation and split
steps below are already done and are given for reference.

Build the channels from the path files with:

```bash
python scripts/prepare_data.py
```

This writes `data/train.npz`, `data/val.npz` and `data/test.npz` (about
140 MB, not in git).

## Contents

| Path | Contents |
|---|---|
| `splits/{train,val,test}/` | CSIGen runs with the paths only: `channel_tx_<i>.npz` for each of the 36 TX, `metadata.yaml` and `split.yaml` |
| `csigen_config.yaml` | CSIGen config of the run |

| Split | Channels |
|---|---|
| train | 8,366 |
| val | 1,096 |
| test | 1,074 |

## Channels built by prepare_data.py

With seed 1, `prepare_data.py` gives each channel an RX speed from a uniform
range of 0 to 90 m/s in a random horizontal direction (maximum Doppler up
to about 1050 Hz). Then it computes the channel on 120 subcarriers at
15 kHz and 14 OFDM symbols of 1/14 ms, and scales each channel to unit
average power.

| Split | RMS delay spread, median | RMS delay spread, 90th percentile | LoS |
|---|---|---|---|
| train | 20 ns | 175 ns | 53% |
| val | 22 ns | 159 ns | 47% |
| test | 24 ns | 141 ns | 56% |

## How the dataset was made (already done)

- CSIGen 0.5.0, Sionna RT 2.2.0, Mitsuba 3.9.1.
- Scene `boston_1` of CSIGen, carrier 3.5 GHz, 6 base stations on rooftops with 6 sectors each (36 TX).
- TX: one element, 3GPP TR 38.901 pattern, V polarization, 10 degrees downtilt. RX: one isotropic element, 1.5 m above ground.
- 300 users sampled per TX, each user associated with its strongest TX and solved only for that TX. 10,536 channels with at least one path.
- The users are stationary in the run. `prepare_data.py` sets the RX velocity when it builds the channels.

Reference only:

```bash
csigen-run --config csigen_config.yaml   # from a folder that holds scenes/boston_1 of CSIGen
```

## How the splits were made (already done)

The users of the test and validation sets are in square blocks of 50 m
that do not have training users. The split has two steps.

Reference only:

```bash
csigen-split --run output/boston_1/20261219_015336 --out splits/stage1 --by area --test-ratio 0.1 --seed 1
csigen-split --run splits/stage1/train --out splits/stage2 --by area --test-ratio 0.1111 --seed 2
# test = stage1/test, val = stage2/test, train = stage2/train
```

The `split.yaml` of `train/` and `val/` describes the second step only.
