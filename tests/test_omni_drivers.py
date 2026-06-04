"""Tests for OMNI solar/geomagnetic driver ingestion.

These cover the new ``load_omni_drivers`` loader and its interaction with the
windowing code: shape, feature ordering (TEC must stay index 0 for the residual
anchor), timestamp-based alignment, leakage safety (drivers may only use the
input-history window), and safe NaN handling.

They write tiny synthetic OMNIWeb CSVs with the real column names to a temp dir,
so no network access or the full 60 MB products are required.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from weather_stgnn.data_ingestion import TemporalSnapshotConfig, xarray_window_to_pyg_data
from weather_stgnn.data_pipeline import (
    OMNIWEB_FILES,
    OMNIWEB_TIME_COLUMN,
    OMNI_DRIVER_SPECS,
    load_omni_drivers,
)


def _toy_tec_dataset(times: pd.DatetimeIndex) -> xr.Dataset:
    lat = np.array([-45.0, 0.0, 45.0], dtype=np.float32)
    lon = np.array([-180.0, -90.0, 0.0, 90.0], dtype=np.float32)
    n = len(times)
    tec = np.arange(n * lat.size * lon.size, dtype=np.float32).reshape(n, lat.size, lon.size)
    return xr.Dataset(
        data_vars={"tecmap": (("nepochs", "lat", "lon"), tec)},
        coords={"nepochs": times, "lat": lat, "lon": lon},
    )


def _write_omniweb_csvs(dirpath: Path, times: pd.DatetimeIndex, values: dict[str, np.ndarray]) -> None:
    """Write the three OMNIWeb CSVs with real column names; unspecified columns are zero."""

    cols_by_file: dict[str, list[tuple[str, str]]] = {}
    for name, (file_key, column) in OMNI_DRIVER_SPECS.items():
        cols_by_file.setdefault(file_key, []).append((name, column))

    for file_key, items in cols_by_file.items():
        frame = {OMNIWEB_TIME_COLUMN: times}
        for name, column in items:
            arr = values.get(name)
            frame[column] = np.zeros(len(times), dtype=float) if arr is None else np.asarray(arr, dtype=float)
        pd.DataFrame(frame).to_csv(Path(dirpath) / OMNIWEB_FILES[file_key], index=False)


def test_load_omni_drivers_mapping_order_and_shape(tmp_path):
    times = pd.date_range("2024-01-01", periods=16, freq="15min")
    ds = _toy_tec_dataset(times)
    consts = {"bz": 1.0, "by": 2.0, "vsw": 3.0, "sym_h": 4.0, "ae": 5.0}
    _write_omniweb_csvs(tmp_path, times, {k: np.full(len(times), v) for k, v in consts.items()})

    drivers = ("bz", "by", "vsw", "sym_h", "ae")
    merged = load_omni_drivers(ds, drivers, omniweb_dir=tmp_path, download=False)

    # TEC stays first; drivers appended in the requested order, each name -> its column.
    assert list(merged.data_vars) == ["tecmap", "bz", "by", "vsw", "sym_h", "ae"]
    for name, value in consts.items():
        assert merged[name].dims == ("nepochs",)
        np.testing.assert_allclose(merged[name].values, value)

    cfg = TemporalSnapshotConfig(
        target_var="tecmap", driver_vars=drivers, history_steps=4, forecast_steps=2, time_dim="nepochs"
    )
    data = xarray_window_to_pyg_data(merged, time_index=6, config=cfg)
    assert data.feature_names == ["tecmap", "bz", "by", "vsw", "sym_h", "ae"]
    assert tuple(data.x.shape) == (12, 4, 6)  # 3x4 nodes, 4 history steps, 1 TEC + 5 drivers
    # Each driver channel is the corresponding global scalar, broadcast to all nodes.
    for feature_index, name in enumerate(drivers, start=1):
        channel = data.x[:, :, feature_index]
        assert float(channel.min()) == consts[name]
        assert float(channel.max()) == consts[name]


def test_load_omni_drivers_aligns_by_timestamp_not_position(tmp_path):
    # OMNI spans a wider range; the TEC dataset is a shifted subset of it.
    omni_times = pd.date_range("2024-01-01 00:00", periods=40, freq="15min")
    _write_omniweb_csvs(tmp_path, omni_times, {"bz": np.arange(40, dtype=float)})

    ds_times = pd.date_range("2024-01-01 02:00", periods=10, freq="15min")  # begins at OMNI step 8
    merged = load_omni_drivers(_toy_tec_dataset(ds_times), ("bz",), omniweb_dir=tmp_path, download=False)

    # If alignment were positional it would read steps 0..9; by timestamp it is 8..17.
    np.testing.assert_allclose(merged["bz"].values, 8.0 + np.arange(10))


def test_drivers_never_use_the_forecast_window(tmp_path):
    omni_times = pd.date_range("2024-01-01", periods=20, freq="15min")
    _write_omniweb_csvs(tmp_path, omni_times, {"bz": np.arange(20, dtype=float)})
    merged = load_omni_drivers(_toy_tec_dataset(omni_times), ("bz",), omniweb_dir=tmp_path, download=False)

    history, forecast, anchor = 4, 3, 9
    cfg = TemporalSnapshotConfig(
        target_var="tecmap", driver_vars=("bz",), history_steps=history, forecast_steps=forecast, time_dim="nepochs"
    )
    data = xarray_window_to_pyg_data(merged, time_index=anchor, config=cfg)

    bz_channel = data.x[0, :, 1].numpy()  # global scalar -> identical across nodes
    # History slice is exactly steps [anchor-history+1 .. anchor] = [6, 7, 8, 9].
    np.testing.assert_allclose(bz_channel, np.arange(anchor - history + 1, anchor + 1))
    # Forecast-window values (10, 11, 12) must never appear among the inputs.
    assert bz_channel.max() == float(anchor)


def test_unknown_driver_name_raises(tmp_path):
    ds = _toy_tec_dataset(pd.date_range("2024-01-01", periods=4, freq="15min"))
    with pytest.raises(KeyError):
        load_omni_drivers(ds, ("not_a_real_driver",), omniweb_dir=tmp_path, download=False)


def test_empty_driver_vars_returns_dataset_unchanged(tmp_path):
    ds = _toy_tec_dataset(pd.date_range("2024-01-01", periods=4, freq="15min"))
    out = load_omni_drivers(ds, (), omniweb_dir=tmp_path, download=False)
    assert out is ds
    assert list(out.data_vars) == ["tecmap"]


def test_small_gap_is_interpolated(tmp_path):
    omni_times = pd.date_range("2024-01-01", periods=12, freq="15min")
    bz = np.arange(12, dtype=float)
    bz[5] = np.nan  # single isolated gap -> within interpolate_limit
    _write_omniweb_csvs(tmp_path, omni_times, {"bz": bz})

    merged = load_omni_drivers(_toy_tec_dataset(omni_times), ("bz",), omniweb_dir=tmp_path, download=False, interpolate_limit=4)
    assert np.isfinite(merged["bz"].values).all()
    assert merged["bz"].values[5] == pytest.approx(5.0)  # linear interp of 4 and 6


def test_large_gap_stays_nan_and_window_is_safe(tmp_path):
    omni_times = pd.date_range("2024-01-01", periods=20, freq="15min")
    bz = np.arange(20, dtype=float)
    bz[8:18] = np.nan
    _write_omniweb_csvs(tmp_path, omni_times, {"bz": bz})

    # interpolate_limit=0 keeps the whole gap NaN for a clean assertion.
    merged = load_omni_drivers(_toy_tec_dataset(omni_times), ("bz",), omniweb_dir=tmp_path, download=False, interpolate_limit=0)
    assert np.isnan(merged["bz"].values[8:18]).all()

    cfg = TemporalSnapshotConfig(
        target_var="tecmap", driver_vars=("bz",), history_steps=4, forecast_steps=2, time_dim="nepochs"
    )
    data = xarray_window_to_pyg_data(merged, time_index=12, config=cfg)  # history [9..12] all NaN
    assert torch.isfinite(data.x).all()  # impute keeps inputs finite
    assert float(data.input_mask[:, :, 1].min()) == 0.0  # but the mask flags the gap as invalid
