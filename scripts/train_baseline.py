#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weather_stgnn.data_ingestion import TemporalSnapshotConfig, xarray_window_to_pyg_data
from weather_stgnn.loss import PhysicsLoss
from weather_stgnn.model import IonosphereSTGNN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal ST-GNN + discrete physics-loss training smoke test.")
    parser.add_argument("--snapshot", default="/tmp/weather_stgnn_synthetic.pt", help="Path to a Step 2 PyG snapshot.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--lambda-physics", type=float, default=0.01)
    parser.add_argument("--method", choices=("grid", "graph"), default="grid")
    parser.add_argument("--create-synthetic-if-missing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    snapshot = Path(args.snapshot)
    if not snapshot.exists():
        if not args.create_synthetic_if_missing:
            raise FileNotFoundError(f"{snapshot} does not exist. Pass --create-synthetic-if-missing for a smoke-test snapshot.")
        _create_synthetic_snapshot(snapshot)

    data = torch.load(snapshot, weights_only=False)
    model = IonosphereSTGNN(
        input_features=data.x.size(-1),
        future_steps=data.y.size(-1),
        hidden_channels=args.hidden_channels,
        spatial_layers=2,
    )
    criterion = PhysicsLoss(lambda_physics=args.lambda_physics, method=args.method)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        pred = model(data.x, data.edge_index, data.edge_weight)
        total, components = criterion(pred, data.y, data=data, return_components=True)
        total.backward()
        optimizer.step()
        print(
            f"epoch={epoch:03d} total={total.item():.6f} "
            f"mse={components['mse'].item():.6f} physics={components['physics'].item():.6f}"
        )


def _create_synthetic_snapshot(path: Path) -> None:
    times = pd.date_range("2024-05-10", periods=8, freq="15min")
    lat = np.linspace(-45.0, 45.0, 5, dtype=np.float32)
    lon = np.linspace(-180.0, 135.0, 8, dtype=np.float32)
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    tec_frames = []
    for t, _ in enumerate(times):
        tec_frames.append(
            10.0
            + 0.1 * t
            + np.sin(np.deg2rad(lat_grid)).astype(np.float32)
            + 0.5 * np.cos(np.deg2rad(lon_grid)).astype(np.float32)
        )
    tec = np.stack(tec_frames).astype(np.float32)
    kp = np.linspace(1.0, 4.0, len(times), dtype=np.float32)
    qd_lat = lat_grid + 2.0 * np.sin(np.deg2rad(lon_grid))
    qd_lon = lon_grid + 3.0 * np.sin(np.deg2rad(lat_grid))
    ds = xr.Dataset(
        data_vars={
            "tecmap": (("time", "lat", "lon"), tec),
            "Kp": (("time",), kp),
            "qd_lat": (("lat", "lon"), qd_lat.astype(np.float32)),
            "qd_lon": (("lat", "lon"), qd_lon.astype(np.float32)),
        },
        coords={"time": times, "lat": lat, "lon": lon},
    )
    data = xarray_window_to_pyg_data(
        ds,
        time_index=4,
        config=TemporalSnapshotConfig(
            target_var="tecmap",
            driver_vars=("Kp",),
            history_steps=4,
            forecast_steps=2,
            qd_lat_var="qd_lat",
            qd_lon_var="qd_lon",
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)


if __name__ == "__main__":
    main()
