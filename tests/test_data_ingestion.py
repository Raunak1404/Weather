import numpy as np
import pandas as pd
import xarray as xr

from weather_stgnn.data_ingestion import TemporalSnapshotConfig, xarray_window_to_pyg_data


def test_xarray_window_to_pyg_preserves_lat_major_node_mapping():
    times = pd.date_range("2024-05-10", periods=6, freq="15min")
    lat = np.array([-45.0, 0.0, 45.0], dtype=np.float32)
    lon = np.array([-180.0, -90.0, 0.0, 90.0], dtype=np.float32)
    tec = np.arange(len(times) * len(lat) * len(lon), dtype=np.float32).reshape(len(times), len(lat), len(lon))
    kp = np.arange(len(times), dtype=np.float32)
    qd_lat = np.broadcast_to(lat[:, None], (len(lat), len(lon))) + 2.0
    qd_lon = np.broadcast_to(lon[None, :], (len(lat), len(lon))) - 3.0

    ds = xr.Dataset(
        data_vars={
            "tecmap": (("time", "lat", "lon"), tec),
            "Kp": (("time",), kp),
            "qd_lat": (("lat", "lon"), qd_lat),
            "qd_lon": (("lat", "lon"), qd_lon),
        },
        coords={"time": times, "lat": lat, "lon": lon},
    )

    data = xarray_window_to_pyg_data(
        ds,
        time_index=3,
        config=TemporalSnapshotConfig(
            target_var="tecmap",
            driver_vars=("Kp",),
            history_steps=3,
            forecast_steps=2,
            qd_lat_var="qd_lat",
            qd_lon_var="qd_lon",
        ),
    )

    assert tuple(data.x.shape) == (12, 3, 2)
    assert tuple(data.y.shape) == (12, 2)
    assert data.feature_names == ["tecmap", "Kp"]
    assert data.grid_ij[0].tolist() == [0, 0]
    assert data.grid_ij[-1].tolist() == [2, 3]
    assert data.x[0, :, 0].tolist() == tec[1:4, 0, 0].tolist()
    assert data.x[5, :, 1].tolist() == kp[1:4].tolist()
    assert data.y[0].tolist() == [tec[4, 0, 0].item(), tec[5, 0, 0].item()]
