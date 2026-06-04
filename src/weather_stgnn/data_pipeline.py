from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import Dataset

from weather_stgnn.data_ingestion import TemporalSnapshotConfig, xarray_window_to_pyg_data
from weather_stgnn.events import EventBlock
from weather_stgnn.geomagnetic_graph import GeomagneticGraph


PUBLIC_S3_HTTPS_BASE = "https://nasa-radiant-data.s3.amazonaws.com/helioai-datasets/ionosphere-data-public"
EVENTS_CSV_URL = "https://raw.githubusercontent.com/FrontierDevelopmentLab/2025-HL-Ionosphere-dataset/main/scripts/events/events.csv"

# Pre-aligned NASA OMNI / OMNIWeb solar-wind & geomagnetic driver products that
# ship alongside the JPLD TEC maps in the same public bucket, already resampled
# to the identical 15-minute cadence and spanning 2010-05 .. 2024-08 (so they
# cover every held-out TEC test window). Missing samples are stored as NaN, not
# fill sentinels, so `impute_missing_linear` + masks handle gaps safely.
OMNIWEB_S3_PREFIX = f"{PUBLIC_S3_HTTPS_BASE}/omniweb"
OMNIWEB_FILES = {
    "indices": "omniweb_indices_15min.csv",
    "magnetic_field": "omniweb_magnetic_field_15min.csv",
    "solar_wind": "omniweb_solar_wind_15min.csv",
}
OMNIWEB_TIME_COLUMN = "all__dates_datetime__"

# Friendly driver name -> (source file key, raw OMNIWeb column). These global
# scalars are broadcast to every node by `_driver_window_to_node_features`.
OMNI_DRIVER_SPECS: dict[str, tuple[str, str]] = {
    # Interplanetary magnetic field (GSE). Southward Bz is the canonical
    # storm-coupling trigger; By/Bx complete the vector.
    "bz": ("magnetic_field", "omniweb__bz_gse__[nT]"),
    "by": ("magnetic_field", "omniweb__by_gse__[nT]"),
    "bx": ("magnetic_field", "omniweb__bx_gse__[nT]"),
    # Solar wind bulk flow.
    "vsw": ("solar_wind", "omniweb__speed__[km/s]"),
    "vx": ("solar_wind", "omniweb__vx_velocity__[km/s]"),
    "vy": ("solar_wind", "omniweb__vy_velocity__[km/s]"),
    "vz": ("solar_wind", "omniweb__vz_velocity__[km/s]"),
    # Geomagnetic activity indices. SYM-H is the high-cadence Dst (ring-current
    # / storm main-phase intensity); AE/AL/AU track the auroral electrojets.
    "ae": ("indices", "omniweb__ae_index__[nT]"),
    "al": ("indices", "omniweb__al_index__[nT]"),
    "au": ("indices", "omniweb__au_index__[nT]"),
    "sym_h": ("indices", "omniweb__sym_h__[nT]"),
    "sym_d": ("indices", "omniweb__sym_d__[nT]"),
    "asy_d": ("indices", "omniweb__asy_d__[nT]"),
}

# Default storm-relevant driver set used for the +drivers A/B experiment: IMF
# (Bz, By), solar-wind speed, ring current (SYM-H), and auroral activity (AE).
# All are high-cadence (15-min) and complete (zero NaN) across the train and the
# three held-out windows, so each carries real within-window temporal signal.
DEFAULT_DRIVER_VARS: tuple[str, ...] = ("bz", "by", "vsw", "sym_h", "ae")


@dataclass(frozen=True)
class VelocityFieldConfig:
    velocity_lat_var: str | None = None
    velocity_lon_var: str | None = None
    fallback_model: str = "empirical"
    constant_velocity: tuple[float, float] = (0.0, 100.0)


class TemporalGraphDataset(Dataset):
    """Build guarded PyG samples lazily from an Xarray dataset."""

    def __init__(
        self,
        ds: xr.Dataset,
        sample_indices: list[int],
        config: TemporalSnapshotConfig,
        *,
        labels: list[str] | None = None,
        velocity_config: VelocityFieldConfig | None = None,
        cache_samples: bool = True,
    ) -> None:
        if labels is not None and len(labels) != len(sample_indices):
            raise ValueError("labels must match sample_indices length")
        self.ds = ds
        self.sample_indices = list(sample_indices)
        self.config = config
        self.labels = labels or ["unknown"] * len(sample_indices)
        self.velocity_config = velocity_config or VelocityFieldConfig()
        self.cache_samples = cache_samples
        self._sample_cache: dict[int, object] = {}
        # The geomagnetic graph is identical for every sample (same grid), so it
        # is built once on first access and reused, avoiding a per-sample KD-tree
        # rebuild and redundant edge-tensor copies when scaling to many samples.
        self._graph: GeomagneticGraph | None = None

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, index: int):
        if self.cache_samples and index in self._sample_cache:
            return self._sample_cache[index]

        time_index = self.sample_indices[index]
        data = xarray_window_to_pyg_data(
            self.ds, time_index=time_index, config=self.config, graph=self._graph
        )
        if self._graph is None:
            self._graph = GeomagneticGraph(
                edge_index=data.edge_index,
                edge_attr=data.edge_attr,
                edge_weight=data.edge_weight,
                node_pos_ecef=data.pos,
                node_geo=data.node_geo,
                node_qd=data.node_qd,
            )
        data.velocity = build_velocity_for_sample(
            ds=self.ds,
            data=data,
            time_index=time_index,
            config=self.config,
            velocity_config=self.velocity_config,
        )
        data.interval_category = self.labels[index]
        data.sample_time_index = int(time_index)
        if self.cache_samples:
            self._sample_cache[index] = data
        return data


def load_jpld_raw_files(
    paths: list[str | Path],
    *,
    spatial_stride: int = 1,
    max_time_steps_per_file: int | None = None,
) -> xr.Dataset:
    """Load raw daily JPLD NetCDF4 gzip files into one in-memory Xarray dataset.

    Files are concatenated in chronological order parsed from the JPLD filename
    (``jpld{DOY}{sub}.{YY}i``) so a multi-year file set spanning different year
    suffixes is not interleaved by a naive alphabetical sort, which would break
    the cadence-contiguity check used to form training windows.
    """

    paths = sorted(paths, key=_jpld_chrono_key)
    datasets: list[xr.Dataset] = []
    for path in paths:
        with gzip.open(path, "rb") as handle:
            ds = xr.open_dataset(handle, engine="h5netcdf").load()
        if spatial_stride > 1:
            ds = ds.isel(nlats=slice(None, None, spatial_stride), nlons=slice(None, None, spatial_stride))
        if max_time_steps_per_file is not None:
            ds = ds.isel(nepochs=slice(0, max_time_steps_per_file))
        if "varepochs" in ds:
            times = pd.to_datetime(ds["varepochs"].values, format="%Y/%m/%d_%H:%M:%S")
            ds = ds.assign_coords(nepochs=times)
        datasets.append(ds[["tecmap"]])

    if not datasets:
        raise ValueError("no JPLD raw files were provided")
    if len(datasets) == 1:
        return datasets[0]
    return xr.concat(datasets, dim="nepochs", data_vars="minimal", coords="minimal", compat="override")


_JPLD_NAME_RE = re.compile(r"jpld(\d{3})(\d)\.(\d{2})i")


def _jpld_chrono_key(path: str | Path) -> tuple:
    """Chronological sort key (year, day-of-year, sub-daily index) from a JPLD name."""

    match = _JPLD_NAME_RE.search(str(path))
    if not match:
        return (9999, 9999, 9999, str(path))
    doy, sub, yy = int(match.group(1)), int(match.group(2)), int(match.group(3))
    return (2000 + yy, doy, sub, str(path))


def load_omni_drivers(
    ds: xr.Dataset,
    driver_vars: Sequence[str],
    *,
    omniweb_dir: str | Path | None = "data/real_subset/omniweb",
    time_dim: str = "nepochs",
    download: bool = True,
    interpolate_limit: int = 4,
) -> xr.Dataset:
    """Merge OMNI solar-wind / geomagnetic drivers onto a TEC dataset.

    Each requested driver (see :data:`OMNI_DRIVER_SPECS` for the friendly names)
    is read from the pre-aligned 15-minute OMNIWeb CSVs, snapped onto ``ds``'s
    ``time_dim`` timestamps, and added as a ``[time]``-shaped data variable named
    after the friendly key. ``xarray_window_to_pyg_data`` then broadcasts every
    such scalar series to all spatial nodes as extra input channels, appended
    *after* the TEC history so ``tecmap`` stays feature index 0 for the residual
    anchor.

    Alignment is leakage-safe by construction: windowing later restricts every
    feature -- TEC and drivers alike -- to the input history slice ``[anchor -
    history + 1, anchor]``, so no driver value from the forecast window is ever
    seen. Small internal gaps are linearly interpolated (up to
    ``interpolate_limit`` steps); larger gaps and series edges are left NaN for
    ``impute_missing_linear`` + the validity masks to handle.
    """

    driver_vars = list(driver_vars)
    if not driver_vars:
        return ds

    unknown = [name for name in driver_vars if name not in OMNI_DRIVER_SPECS]
    if unknown:
        raise KeyError(
            f"unknown driver variable(s) {unknown}; "
            f"available: {sorted(OMNI_DRIVER_SPECS)}"
        )

    timestamps = dataset_timestamps(ds, time_dim)
    needed_files = {OMNI_DRIVER_SPECS[name][0] for name in driver_vars}
    frames = {key: _read_omniweb_csv(key, omniweb_dir, download) for key in needed_files}

    out = ds
    for name in driver_vars:
        file_key, column = OMNI_DRIVER_SPECS[name]
        if column not in frames[file_key].columns:
            raise KeyError(f"column {column!r} for driver {name!r} not found in {OMNIWEB_FILES[file_key]!r}")
        aligned = _align_series_to_timestamps(frames[file_key][column], timestamps, interpolate_limit)
        out = out.assign({name: (time_dim, aligned)})
    return out


def _read_omniweb_csv(file_key: str, omniweb_dir: str | Path | None, download: bool) -> pd.DataFrame:
    """Load one OMNIWeb CSV (local if present, else fetch from the public bucket)."""

    file_name = OMNIWEB_FILES[file_key]
    local_path = Path(omniweb_dir) / file_name if omniweb_dir is not None else None
    source: str | Path
    if local_path is not None and local_path.exists():
        source = local_path
    elif download:
        if local_path is not None:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            urlretrieve(f"{OMNIWEB_S3_PREFIX}/{file_name}", local_path)
            source = local_path
        else:
            source = f"{OMNIWEB_S3_PREFIX}/{file_name}"
    else:
        raise FileNotFoundError(
            f"OMNIWeb file {file_name!r} not found under {omniweb_dir!r} and download=False"
        )
    return pd.read_csv(source, parse_dates=[OMNIWEB_TIME_COLUMN]).set_index(OMNIWEB_TIME_COLUMN)


def _align_series_to_timestamps(
    series: pd.Series,
    timestamps: pd.DatetimeIndex,
    interpolate_limit: int,
) -> np.ndarray:
    """Snap a native 15-min driver series onto the dataset's exact timestamps.

    Uses a nearest-match within a half-cadence tolerance so identically-gridded
    samples line up exactly while sub-minute jitter is tolerated; samples with no
    OMNIWeb neighbour inside the tolerance become NaN (a genuine gap).
    """

    clean = series[~series.index.duplicated(keep="first")].sort_index()
    target = pd.DatetimeIndex(timestamps)
    aligned = clean.reindex(target, method="nearest", tolerance=pd.Timedelta("7min30s"))
    if interpolate_limit and interpolate_limit > 0:
        aligned = aligned.interpolate(method="linear", limit=interpolate_limit, limit_area="inside")
    return aligned.to_numpy(dtype="float32")


def valid_sequential_anchor_indices(
    timestamps: pd.DatetimeIndex,
    *,
    history_steps: int,
    forecast_steps: int,
    cadence_minutes: int = 15,
) -> list[int]:
    """Return anchor indices whose context+target window is cadence-contiguous."""

    cadence = pd.Timedelta(minutes=cadence_minutes)
    indices: list[int] = []
    for anchor in range(history_steps - 1, len(timestamps) - forecast_steps):
        start = anchor - history_steps + 1
        end = anchor + forecast_steps + 1
        diffs = timestamps[start:end].to_series().diff().iloc[1:]
        if len(diffs) and bool((diffs == cadence).all()):
            indices.append(anchor)
    return indices


def dataset_timestamps(ds: xr.Dataset, time_dim: str = "nepochs") -> pd.DatetimeIndex:
    if time_dim in ds.coords:
        values = ds[time_dim].values
        if np.issubdtype(values.dtype, np.datetime64):
            return pd.DatetimeIndex(values)
    if "varepochs" in ds:
        return pd.to_datetime(ds["varepochs"].values, format="%Y/%m/%d_%H:%M:%S")
    raise ValueError(f"could not infer timestamps from {time_dim!r} or varepochs")


def label_indices_by_blocks(
    timestamps: pd.DatetimeIndex,
    indices: list[int],
    blocks: list[EventBlock],
) -> list[str]:
    labels: list[str] = []
    for idx in indices:
        sample_time = pd.Timestamp(timestamps[idx])
        label = "quiet"
        for block in blocks:
            if block.start <= sample_time < block.end:
                label = block.category
                break
        labels.append(label)
    return labels


def build_velocity_for_sample(
    *,
    ds: xr.Dataset,
    data,
    time_index: int,
    config: TemporalSnapshotConfig,
    velocity_config: VelocityFieldConfig,
) -> torch.Tensor:
    if velocity_config.velocity_lat_var and velocity_config.velocity_lon_var:
        loaded = _velocity_from_dataset(
            ds=ds,
            time_index=time_index,
            future_steps=config.forecast_steps,
            time_dim=config.time_dim or "nepochs",
            lat_var=velocity_config.velocity_lat_var,
            lon_var=velocity_config.velocity_lon_var,
            num_nodes=data.y.size(0),
        )
        if loaded is not None:
            return loaded

    return empirical_velocity_field(
        data.node_geo,
        future_steps=data.y.size(1),
        model=velocity_config.fallback_model,
        constant_velocity=velocity_config.constant_velocity,
    )


def empirical_velocity_field(
    node_geo: torch.Tensor,
    *,
    future_steps: int,
    model: str = "empirical",
    constant_velocity: tuple[float, float] = (0.0, 100.0),
    cadence_seconds: float = 900.0,
) -> torch.Tensor:
    """Deterministic baseline plasma drift `[num_nodes, future_steps, 2]`."""

    node_geo = node_geo.float()
    lat = node_geo[:, 0]
    lon = node_geo[:, 1]
    velocity = torch.empty((node_geo.size(0), future_steps, 2), dtype=torch.float32)
    velocity[..., 0] = float(constant_velocity[0])
    velocity[..., 1] = float(constant_velocity[1])
    if model == "constant":
        return velocity
    if model not in ("local_time", "empirical"):
        raise ValueError("velocity model must be constant, local_time, or empirical")

    # Advance the diurnal phase by the real elapsed fraction of a day per step,
    # not a full 2*pi rotation across the (short) forecast window.
    t_index = torch.arange(future_steps, dtype=torch.float32)
    phase = 2.0 * torch.pi * (t_index * float(cadence_seconds)) / 86400.0
    local_angle = torch.deg2rad(lon).view(-1, 1) + phase.view(1, -1)
    if model == "empirical":
        velocity[..., 0] = 20.0 * torch.sin(torch.deg2rad(lat)).view(-1, 1) * torch.sin(local_angle)
        velocity[..., 1] = float(constant_velocity[1]) + 40.0 * torch.cos(local_angle)
    else:
        velocity[..., 0] = float(constant_velocity[1]) * 0.25 * torch.sin(torch.deg2rad(lat)).view(-1, 1)
        velocity[..., 1] = float(constant_velocity[1]) * torch.cos(local_angle)
    return velocity


def chronological_split_with_embargo(
    indices: list[int],
    *,
    embargo: int,
    train_fraction: float = 0.7,
) -> tuple[list[int], list[int]]:
    """Split anchor indices in time with a leakage-safe embargo gap.

    An anchor's window spans timesteps ``[idx - history + 1, idx + forecast]``,
    so two anchors have disjoint windows only when their index gap is at least
    ``embargo = history + forecast``. Validation anchors closer than the embargo
    to the last training anchor are dropped so no validation context window can
    contain a frame a training target was fit on.
    """

    ordered = sorted(indices)
    n = len(ordered)
    if n < 2:
        raise RuntimeError("need at least 2 contiguous windows to form train/validation splits")

    cut = max(1, min(n - 1, round(n * train_fraction)))
    while cut >= 1:
        train = ordered[:cut]
        boundary = train[-1] + embargo
        validation = [idx for idx in ordered[cut:] if idx >= boundary]
        if validation:
            return train, validation
        cut -= 1

    # Fully contiguous and too short for an embargo: drop the boundary window.
    mid = n // 2
    train = ordered[:mid]
    validation = ordered[mid + 1:] or ordered[-1:]
    return train, validation


def compute_feature_stats(dataset) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-feature mean/std over valid (pre-imputation) input values."""

    sums: torch.Tensor | None = None
    sq_sums: torch.Tensor | None = None
    counts: torch.Tensor | None = None
    for i in range(len(dataset)):
        sample = dataset[i]
        num_features = sample.x.size(-1)
        x = sample.x.reshape(-1, num_features).double()
        mask = getattr(sample, "input_mask", None)
        m = torch.ones_like(x) if mask is None else mask.reshape(-1, num_features).double()
        if sums is None:
            sums = torch.zeros(num_features, dtype=torch.float64)
            sq_sums = torch.zeros(num_features, dtype=torch.float64)
            counts = torch.zeros(num_features, dtype=torch.float64)
        sums += (x * m).sum(0)
        sq_sums += (x * x * m).sum(0)
        counts += m.sum(0)

    if sums is None:
        raise RuntimeError("cannot compute feature statistics from an empty dataset")
    counts = counts.clamp_min(1.0)
    mean = sums / counts
    var = (sq_sums / counts - mean.square()).clamp_min(0.0)
    std = var.sqrt().clamp_min(1e-6)
    return mean.float(), std.float()


def download_real_smoke_subset(root: str | Path) -> tuple[list[Path], Path]:
    """Download two small public raw JPLD days and the event catalog."""

    root = Path(root)
    raw_dir = root / "jpld" / "raw" / "2024"
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = ["jpld0100.24i.nc.gz", "jpld0200.24i.nc.gz", "jpld1310.24i.nc.gz"]
    paths: list[Path] = []
    for file_name in files:
        target = raw_dir / file_name
        if not target.exists():
            urlretrieve(f"{PUBLIC_S3_HTTPS_BASE}/jpld/raw/2024/{file_name}", target)
        paths.append(target)

    events_path = root / "events" / "events.csv"
    events_path.parent.mkdir(parents=True, exist_ok=True)
    if not events_path.exists():
        urlretrieve(EVENTS_CSV_URL, events_path)
    return paths, events_path


def _velocity_from_dataset(
    *,
    ds: xr.Dataset,
    time_index: int,
    future_steps: int,
    time_dim: str,
    lat_var: str,
    lon_var: str,
    num_nodes: int,
) -> torch.Tensor | None:
    if lat_var not in ds or lon_var not in ds:
        return None
    start = time_index + 1
    end = start + future_steps
    components = []
    for name in (lat_var, lon_var):
        values = ds[name].isel({time_dim: slice(start, end)}).values
        arr = np.asarray(values, dtype=np.float32)
        arr = arr.reshape(future_steps, num_nodes).T
        components.append(arr)
    velocity = np.stack(components, axis=-1)
    return torch.from_numpy(np.nan_to_num(velocity, nan=0.0, posinf=0.0, neginf=0.0)).float()
