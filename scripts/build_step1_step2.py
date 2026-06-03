#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weather_stgnn.data_ingestion import TemporalSnapshotConfig, open_xarray_dataset, xarray_window_to_pyg_data
from weather_stgnn.events import event_windows, exclusion_intervals, load_kp_event_catalog


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build one TEC PyG snapshot and geomagnetic graph.")
    parser.add_argument("--input", required=True, help="NetCDF/HDF5/Zarr path or object-store URI.")
    parser.add_argument("--output", required=True, help="Output .pt file for torch.save(Data).")
    parser.add_argument("--target-var", default="tecmap", help="TEC/electron-density variable name.")
    parser.add_argument("--driver-vars", nargs="*", default=[], help="Time-aligned global or gridded driver variables.")
    parser.add_argument("--history-steps", type=int, default=8, help="Number of 15-minute context steps.")
    parser.add_argument("--forecast-steps", type=int, default=1, help="Number of forecast target steps.")
    parser.add_argument("--time-index", type=int, default=None, help="Index of final context frame.")
    parser.add_argument("--anchor-time", default=None, help="Timestamp of final context frame.")
    parser.add_argument("--time-dim", default=None, help="Override time dimension name.")
    parser.add_argument("--lat-name", default=None, help="Override latitude coordinate/dimension name.")
    parser.add_argument("--lon-name", default=None, help="Override longitude coordinate/dimension name.")
    parser.add_argument("--qd-lat-var", default=None, help="Quasi-dipole latitude variable.")
    parser.add_argument("--qd-lon-var", default=None, help="Quasi-dipole longitude variable.")
    parser.add_argument("--engine", default=None, help="Xarray backend engine, e.g. h5netcdf.")
    parser.add_argument("--event-catalog", default=None, help="Optional Kp event catalog CSV.")
    parser.add_argument("--holdout-event-id", nargs="*", default=None, help="Events to exclude from training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TemporalSnapshotConfig(
        target_var=args.target_var,
        driver_vars=tuple(args.driver_vars),
        history_steps=args.history_steps,
        forecast_steps=args.forecast_steps,
        time_dim=args.time_dim,
        lat_name=args.lat_name,
        lon_name=args.lon_name,
        qd_lat_var=args.qd_lat_var,
        qd_lon_var=args.qd_lon_var,
    )

    if args.event_catalog:
        catalog = load_kp_event_catalog(args.event_catalog)
        windows = event_windows(catalog, event_ids=args.holdout_event_id)
        exclusions = exclusion_intervals(windows, context_steps=args.history_steps)
        print(f"Loaded {len(windows)} holdout event windows; {len(exclusions)} merged exclusion intervals.")

    with open_xarray_dataset(args.input, engine=args.engine) as ds:
        data = xarray_window_to_pyg_data(
            ds,
            time_index=args.time_index,
            anchor_time=args.anchor_time,
            config=cfg,
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output)
    print(f"Saved {output}")
    print(f"x={tuple(data.x.shape)} y={tuple(data.y.shape)} edges={data.edge_index.size(1):,}")
    print(f"grid_shape={tuple(data.grid_shape.tolist())} inferred_coords={bool(data.coord_mapping_inferred)}")


if __name__ == "__main__":
    main()
