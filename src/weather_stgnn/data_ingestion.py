from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch_geometric.data import Data

from weather_stgnn.geomagnetic_graph import (
    GeomagneticGraph,
    GeomagneticGraphConfig,
    build_geomagnetic_graph,
    regular_lat_lon_grid,
)


TIME_CANDIDATES = ("time", "Datetime", "datetime", "epoch", "nepochs", "timestamp")
LAT_CANDIDATES = ("lat", "latitude", "gdlat", "grid_lat", "nlats")
LON_CANDIDATES = ("lon", "longitude", "gdlon", "grid_lon", "nlons")


@dataclass(frozen=True)
class TemporalSnapshotConfig:
    target_var: str = "tecmap"
    driver_vars: tuple[str, ...] = ()
    history_steps: int = 8
    forecast_steps: int = 1
    include_target_history: bool = True
    time_dim: str | None = None
    lat_name: str | None = None
    lon_name: str | None = None
    qd_lat_var: str | None = None
    qd_lon_var: str | None = None
    infer_regular_grid: bool = True
    graph: GeomagneticGraphConfig = GeomagneticGraphConfig()


@dataclass(frozen=True)
class GridMapping:
    lat_grid: np.ndarray
    lon_grid: np.ndarray
    qd_lat_grid: np.ndarray | None
    qd_lon_grid: np.ndarray | None
    lat_name: str
    lon_name: str
    inferred: bool = False

    @property
    def shape(self) -> tuple[int, int]:
        return self.lat_grid.shape

    @property
    def node_count(self) -> int:
        return int(np.prod(self.shape))

    @property
    def node_lat(self) -> np.ndarray:
        return self.lat_grid.reshape(-1)

    @property
    def node_lon(self) -> np.ndarray:
        return self.lon_grid.reshape(-1)

    @property
    def grid_ij(self) -> np.ndarray:
        rows, cols = np.indices(self.shape)
        return np.column_stack([rows.reshape(-1), cols.reshape(-1)])


@contextmanager
def open_xarray_dataset(
    uri: str | Path,
    *,
    engine: str | None = None,
    chunks: dict | str | None = "auto",
    storage_options: dict | None = None,
) -> Iterator[xr.Dataset]:
    """Open a local or object-store Xarray dataset without scraping archives.

    `gs://` paths are opened anonymously through fsspec/gcsfs. For remote HDF5
    or NetCDF, the file handle is intentionally kept open for the context
    lifetime so lazy Xarray reads remain valid.
    """

    uri_str = str(uri)
    handles = []
    try:
        if uri_str.endswith(".zarr"):
            ds = xr.open_zarr(uri_str, chunks=chunks, storage_options=storage_options)
        elif uri_str.startswith("gs://"):
            import fsspec

            options = {"token": "anon"}
            if storage_options:
                options.update(storage_options)
            handle = fsspec.open(uri_str, mode="rb", **options).open()
            handles.append(handle)
            ds = xr.open_dataset(handle, engine=engine or "h5netcdf", chunks=chunks)
        else:
            ds = xr.open_dataset(uri_str, engine=engine, chunks=chunks)
        yield ds
    finally:
        try:
            ds.close()
        except UnboundLocalError:
            pass
        for handle in handles:
            handle.close()


def xarray_window_to_pyg_data(
    ds: xr.Dataset,
    *,
    time_index: int | None = None,
    anchor_time: str | pd.Timestamp | None = None,
    config: TemporalSnapshotConfig | None = None,
    graph: GeomagneticGraph | None = None,
) -> Data:
    """Convert one aligned temporal window into a PyG `Data` object.

    The output uses `x` with shape `[num_nodes, history_steps, num_features]`.
    The target `y` uses shape `[num_nodes, forecast_steps]`.
    """

    cfg = config or TemporalSnapshotConfig()
    if cfg.target_var not in ds:
        raise KeyError(f"target variable {cfg.target_var!r} not present in dataset")

    time_dim = cfg.time_dim or _find_time_dim(ds[cfg.target_var])
    target = _ensure_time_lat_lon(ds[cfg.target_var], time_dim=time_dim, cfg=cfg)
    grid = extract_grid_mapping(ds, target, cfg)

    if time_index is None and anchor_time is None:
        time_index = cfg.history_steps - 1
    anchor_idx = _resolve_anchor_index(target[time_dim], time_index=time_index, anchor_time=anchor_time)
    start_idx = anchor_idx - cfg.history_steps + 1
    end_idx = anchor_idx + 1
    target_start = anchor_idx + 1
    target_end = target_start + cfg.forecast_steps
    if start_idx < 0:
        raise ValueError("not enough history before requested time index")
    if target_end > target.sizes[time_dim]:
        raise ValueError("not enough forecast horizon after requested time index")

    feature_blocks: list[np.ndarray] = []
    feature_names: list[str] = []

    if cfg.include_target_history:
        context = target.isel({time_dim: slice(start_idx, end_idx)}).transpose(time_dim, "lat", "lon")
        target_history = np.asarray(context.values, dtype=np.float32)
        feature_blocks.append(_image_window_to_node_features(target_history))
        feature_names.append(cfg.target_var)

    for driver_var in cfg.driver_vars:
        if driver_var not in ds:
            raise KeyError(f"driver variable {driver_var!r} not present in dataset")
        driver = ds[driver_var]
        driver_block = _driver_window_to_node_features(
            driver,
            time_dim=time_dim,
            start_idx=start_idx,
            end_idx=end_idx,
            grid_shape=grid.shape,
        )
        feature_blocks.append(driver_block)
        feature_names.append(driver_var)

    if not feature_blocks:
        raise ValueError("no feature blocks were selected")

    x_np = np.concatenate(feature_blocks, axis=2)
    y_window = target.isel({time_dim: slice(target_start, target_end)}).transpose(time_dim, "lat", "lon")
    y_np = np.asarray(y_window.values, dtype=np.float32).reshape(cfg.forecast_steps, grid.node_count).T
    x_np, input_mask_np = impute_missing_linear(x_np, time_axis=1)
    y_np, loss_mask_np = impute_missing_linear(y_np, time_axis=1)

    graph_obj = graph or build_geomagnetic_graph(
        grid.lat_grid,
        grid.lon_grid,
        grid.qd_lat_grid,
        grid.qd_lon_grid,
        config=cfg.graph,
    )

    data = Data(
        x=torch.from_numpy(x_np).float(),
        y=torch.from_numpy(y_np).float(),
        edge_index=graph_obj.edge_index,
        edge_attr=graph_obj.edge_attr,
        edge_weight=graph_obj.edge_weight,
        pos=graph_obj.node_pos_ecef,
    )
    data.node_geo = graph_obj.node_geo
    data.node_qd = graph_obj.node_qd
    data.grid_ij = torch.from_numpy(grid.grid_ij).long()
    data.grid_shape = torch.tensor(grid.shape, dtype=torch.long)
    data.input_mask = torch.from_numpy(input_mask_np).float()
    data.loss_mask = torch.from_numpy(loss_mask_np).float()
    data.feature_names = feature_names
    data.context_times = _time_values_to_strings(target[time_dim].isel({time_dim: slice(start_idx, end_idx)}).values)
    data.target_times = _time_values_to_strings(target[time_dim].isel({time_dim: slice(target_start, target_end)}).values)
    data.coord_mapping_inferred = bool(grid.inferred)
    return data


def impute_missing_linear(values: np.ndarray, *, time_axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate NaNs along time and return the original validity mask.

    Any series with no finite values is filled with zero. Any remaining
    non-finite value after interpolation is also zeroed.
    """

    arr = np.asarray(values, dtype=np.float32)
    valid_mask = np.isfinite(arr).astype(np.float32)
    moved = np.moveaxis(arr, time_axis, -1)
    flat = moved.reshape(-1, moved.shape[-1])
    x_idx = np.arange(flat.shape[-1], dtype=np.float32)

    for row in flat:
        finite = np.isfinite(row)
        count = int(finite.sum())
        if count == row.size:
            continue
        if count == 0:
            row[:] = 0.0
        elif count == 1:
            row[:] = row[finite][0]
        else:
            row[:] = np.interp(x_idx, x_idx[finite], row[finite]).astype(np.float32)

    imputed = np.moveaxis(flat.reshape(moved.shape), -1, time_axis)
    imputed = np.nan_to_num(imputed, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return imputed, valid_mask


def extract_grid_mapping(ds: xr.Dataset, target: xr.DataArray, cfg: TemporalSnapshotConfig) -> GridMapping:
    """Extract geographic and optional quasi-dipole coordinate grids."""

    lat_name = "lat" if "lat" in target.coords else _pick_present_name(target.coords, LAT_CANDIDATES)
    lon_name = "lon" if "lon" in target.coords else _pick_present_name(target.coords, LON_CANDIDATES)

    inferred = False
    if lat_name is None or lon_name is None:
        if not cfg.infer_regular_grid:
            raise ValueError("latitude/longitude coordinates were not found")
        lat_grid, lon_grid = _infer_regular_center_grid(target.sizes["lat"], target.sizes["lon"])
        lat_name = lat_name or "lat"
        lon_name = lon_name or "lon"
        inferred = True
    else:
        lat_grid, lon_grid = _coordinate_grids(target[lat_name].values, target[lon_name].values)

    qd_lat_grid = _optional_grid(ds, cfg.qd_lat_var, target.shape[-2:])
    qd_lon_grid = _optional_grid(ds, cfg.qd_lon_var, target.shape[-2:])

    return GridMapping(
        lat_grid=lat_grid,
        lon_grid=lon_grid,
        qd_lat_grid=qd_lat_grid,
        qd_lon_grid=qd_lon_grid,
        lat_name=lat_name,
        lon_name=lon_name,
        inferred=inferred,
    )


def _ensure_time_lat_lon(data: xr.DataArray, *, time_dim: str, cfg: TemporalSnapshotConfig) -> xr.DataArray:
    lat_dim = cfg.lat_name or _pick_present_name(data.dims, LAT_CANDIDATES)
    lon_dim = cfg.lon_name or _pick_present_name(data.dims, LON_CANDIDATES)

    if lat_dim is None or lon_dim is None:
        spatial_dims = [dim for dim in data.dims if dim != time_dim]
        if len(spatial_dims) < 2:
            raise ValueError(f"cannot infer spatial dims for {data.name}: dims={data.dims}")
        lat_dim, lon_dim = spatial_dims[-2], spatial_dims[-1]

    rename: dict[str, str] = {}
    swap: dict[str, str] = {}
    if lat_dim != "lat" and "lat" in data.coords and data["lat"].dims == (lat_dim,):
        swap[lat_dim] = "lat"
    elif lat_dim != "lat":
        rename[lat_dim] = "lat"
    if lon_dim != "lon" and "lon" in data.coords and data["lon"].dims == (lon_dim,):
        swap[lon_dim] = "lon"
    elif lon_dim != "lon":
        rename[lon_dim] = "lon"
    out = data.swap_dims(swap) if swap else data
    if rename:
        out = out.rename(rename)
    return out.transpose(time_dim, "lat", "lon")


def _driver_window_to_node_features(
    driver: xr.DataArray,
    *,
    time_dim: str,
    start_idx: int,
    end_idx: int,
    grid_shape: tuple[int, int],
) -> np.ndarray:
    if time_dim not in driver.dims:
        values = np.asarray(driver.values, dtype=np.float32)
        values = np.broadcast_to(values.reshape(1, -1), (end_idx - start_idx, values.size))
        return np.broadcast_to(values[None, :, :], (grid_shape[0] * grid_shape[1], values.shape[0], values.shape[1])).copy()

    window = driver.isel({time_dim: slice(start_idx, end_idx)})
    lat_dim = _pick_present_name(window.dims, LAT_CANDIDATES)
    lon_dim = _pick_present_name(window.dims, LON_CANDIDATES)

    if lat_dim and lon_dim:
        renamed = window.rename({lat_dim: "lat", lon_dim: "lon"}).transpose(time_dim, "lat", "lon", ...)
        values = np.asarray(renamed.values, dtype=np.float32)
        return _image_window_to_node_features(values)

    values = np.asarray(window.values, dtype=np.float32)
    values = values.reshape(values.shape[0], -1)
    return np.broadcast_to(
        values[None, :, :],
        (grid_shape[0] * grid_shape[1], values.shape[0], values.shape[1]),
    ).copy()


def _image_window_to_node_features(values: np.ndarray) -> np.ndarray:
    if values.ndim == 3:
        time_steps, height, width = values.shape
        return values.reshape(time_steps, height * width).T[:, :, None]
    if values.ndim > 3:
        time_steps, height, width = values.shape[:3]
        trailing = int(np.prod(values.shape[3:]))
        return values.reshape(time_steps, height * width, trailing).transpose(1, 0, 2)
    raise ValueError(f"expected image window with at least 3 dims, got shape {values.shape}")


def _find_time_dim(data: xr.DataArray) -> str:
    dim = _pick_present_name(data.dims, TIME_CANDIDATES)
    if dim is None:
        raise ValueError(f"time dimension not found in {data.name}: dims={data.dims}")
    return dim


def _pick_present_name(names: Sequence[str] | xr.core.coordinates.DataArrayCoordinates, candidates: Sequence[str]) -> str | None:
    available = set(names)
    for candidate in candidates:
        if candidate in available:
            return candidate
    return None


def _resolve_anchor_index(
    time_coord: xr.DataArray,
    *,
    time_index: int | None,
    anchor_time: str | pd.Timestamp | None,
) -> int:
    if time_index is not None and anchor_time is not None:
        raise ValueError("pass either time_index or anchor_time, not both")
    if time_index is not None:
        if time_index < 0:
            time_index = time_coord.size + time_index
        if time_index < 0 or time_index >= time_coord.size:
            raise IndexError(f"time_index {time_index} out of range")
        return int(time_index)
    if anchor_time is None:
        raise ValueError("either time_index or anchor_time must be provided to resolve an anchor")

    index = pd.Index(pd.to_datetime(time_coord.values))
    anchor = pd.Timestamp(anchor_time)
    positions = np.flatnonzero(index == anchor)
    if positions.size == 0:
        raise KeyError(f"anchor_time {anchor.isoformat()} not found in time coordinate")
    return int(positions[0])


def _coordinate_grids(lat_values: np.ndarray, lon_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat_arr = np.asarray(lat_values, dtype=np.float64)
    lon_arr = np.asarray(lon_values, dtype=np.float64)
    if lat_arr.ndim == 1 and lon_arr.ndim == 1:
        return regular_lat_lon_grid(lat_arr, lon_arr)
    if lat_arr.ndim == 2 and lon_arr.ndim == 2 and lat_arr.shape == lon_arr.shape:
        return lat_arr, lon_arr
    raise ValueError(f"unsupported lat/lon coordinate shapes: {lat_arr.shape}, {lon_arr.shape}")


def _infer_regular_center_grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    lat = np.linspace(-90.0 + 90.0 / height, 90.0 - 90.0 / height, height)
    lon = np.linspace(-180.0, 180.0, width, endpoint=False)
    return regular_lat_lon_grid(lat, lon)


def _optional_grid(ds: xr.Dataset, name: str | None, expected_shape: tuple[int, int]) -> np.ndarray | None:
    if name is None:
        return None
    if name not in ds:
        raise KeyError(f"coordinate variable {name!r} not present in dataset")

    values = np.asarray(ds[name].values, dtype=np.float64)
    if values.ndim > 2:
        values = values.reshape((-1,) + values.shape[-2:])[0]
    if values.shape != expected_shape:
        raise ValueError(f"{name!r} shape {values.shape} does not match spatial grid {expected_shape}")
    return values


def _time_values_to_strings(values: np.ndarray) -> list[str]:
    if np.issubdtype(values.dtype, np.datetime64):
        return [pd.Timestamp(value).isoformat() for value in values]
    return [str(value) for value in np.ravel(values)]
