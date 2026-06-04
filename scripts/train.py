#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weather_stgnn.data_ingestion import TemporalSnapshotConfig
from weather_stgnn.data_pipeline import (
    TemporalGraphDataset,
    VelocityFieldConfig,
    chronological_split_with_embargo,
    compute_feature_stats,
    dataset_timestamps,
    download_real_smoke_subset,
    label_indices_by_blocks,
    load_jpld_raw_files,
    load_omni_drivers,
    valid_sequential_anchor_indices,
)
from weather_stgnn.events import build_event_blocks, load_kp_event_catalog, split_event_blocks
from weather_stgnn.loss import PhysicsLoss
from weather_stgnn.model import IonosphereSTGNN
from weather_stgnn.training import (
    PhysicsLambdaScheduler,
    add_metric,
    masked_mape,
    stratified_metric_bucket,
    summarize_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guarded ST-GNN training loop for real/smoke ionosphere data.")
    parser.add_argument("--data-root", default="data/real_subset", help="Root for local real-data subset.")
    parser.add_argument("--jpld-files", nargs="*", default=None, help="Local raw JPLD .nc.gz files.")
    parser.add_argument("--event-catalog", default=None, help="Kp event catalog CSV.")
    parser.add_argument("--download-real-smoke-subset", action="store_true", help="Download three small public raw JPLD days and events.csv.")
    parser.add_argument("--spatial-stride", type=int, default=5, help="Downsample raw 180x360 grid by this stride; 5 gives 36x72.")
    parser.add_argument("--max-time-steps-per-file", type=int, default=96, help="Limit time steps per raw daily file for smoke runs.")
    parser.add_argument(
        "--driver-vars", nargs="*", default=[], metavar="NAME",
        help="OMNI solar-wind/geomagnetic driver channels to append after TEC (which stays feature 0). "
             "Choices: bz by bx vsw vx vy vz ae al au sym_h sym_d asy_d. Empty (default) = TEC-only baseline.",
    )
    parser.add_argument("--omniweb-dir", default="data/real_subset/omniweb", help="Directory holding the pre-aligned omniweb_*_15min.csv driver files.")
    parser.add_argument("--max-samples-per-split", type=int, default=8)
    parser.add_argument("--history-steps", type=int, default=4)
    parser.add_argument("--future-steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--spatial-layers", type=int, default=4, help="Number of graph-conv layers in model.")
    parser.add_argument("--conv-type", choices=("graphconv", "gcn"), default="graphconv", help="Spatial conv operator.")
    parser.add_argument("--no-graph", action="store_true", help="Ablation: feed empty edges so the spatial convs do no message passing (GRU + residual only). Isolates the graph's contribution.")
    parser.add_argument("--output-activation", choices=("softplus", "relu", "none"), default="relu", help="Force non-negative TEC output.")
    parser.add_argument("--no-residual-forecast", dest="residual_forecast", action="store_false", help="Predict the absolute TEC field instead of a delta from the last frame.")
    parser.set_defaults(residual_forecast=True)
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for DataLoader.")
    parser.add_argument("--lambda-physics", type=float, default=0.05)
    parser.add_argument("--lambda-warmup-epochs", type=int, default=5)
    parser.add_argument("--lambda-ramp-epochs", type=int, default=10)
    parser.add_argument("--physics-method", choices=("grid", "graph"), default="grid")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="Directory to save training model checkpoints.")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    jpld_files = [Path(p) for p in args.jpld_files or []]
    event_catalog_path = Path(args.event_catalog) if args.event_catalog else None
    if args.download_real_smoke_subset:
        jpld_files, event_catalog_path = download_real_smoke_subset(args.data_root)
    if not jpld_files:
        raise FileNotFoundError("No JPLD files provided. Pass --jpld-files or --download-real-smoke-subset.")
    if event_catalog_path is None:
        raise FileNotFoundError("No event catalog provided. Pass --event-catalog or --download-real-smoke-subset.")

    ds = load_jpld_raw_files(
        jpld_files,
        spatial_stride=args.spatial_stride,
        max_time_steps_per_file=args.max_time_steps_per_file,
    )
    # Merge any requested solar/geomagnetic drivers as time-only data variables,
    # aligned to the 15-min nepochs cadence. They become extra input channels
    # (after TEC) via TemporalSnapshotConfig.driver_vars below.
    ds = load_omni_drivers(ds, args.driver_vars, omniweb_dir=args.omniweb_dir)
    if args.driver_vars:
        print(f"drivers merged ({len(args.driver_vars)}): {list(args.driver_vars)}")
    timestamps = dataset_timestamps(ds, "nepochs")
    spatial_shape = (int(ds.sizes["nlats"]), int(ds.sizes["nlons"]))
    if spatial_shape[0] < 36 or spatial_shape[1] < 72:
        raise ValueError(
            f"grid {spatial_shape} is too coarse for discrete physics; "
            "use --spatial-stride <= 5 for at least 36x72 nodes"
        )
    cfg = TemporalSnapshotConfig(
        target_var="tecmap",
        driver_vars=tuple(args.driver_vars),
        history_steps=args.history_steps,
        forecast_steps=args.future_steps,
        time_dim="nepochs",
    )
    all_indices = valid_sequential_anchor_indices(
        timestamps,
        history_steps=args.history_steps,
        forecast_steps=args.future_steps,
    )
    if not all_indices:
        raise RuntimeError("No cadence-contiguous training windows found.")

    catalog = load_kp_event_catalog(event_catalog_path)
    blocks = build_event_blocks(
        catalog,
        date_start=timestamps.min(),
        date_end=timestamps.max() + pd.Timedelta(minutes=15),
        block_days=5,
        active_kp_threshold=5.0,
    )
    blocks = [block for block in blocks if indices_for_blocks(timestamps, all_indices, [block])]
    splits = split_event_blocks(blocks, seed=args.seed) if blocks else {"train": [], "validation": [], "test": []}
    split_indices = {
        name: indices_for_blocks(timestamps, all_indices, split_blocks)
        for name, split_blocks in splits.items()
    }

    # Tiny smoke subsets can have too few complete 5-day blocks for the event
    # split to populate both train and validation. Fall back to a chronological
    # split with an embargo gap so no validation window can overlap a train
    # window (the previous hardcoded 2024-05-01 cutoff leaked and could crash).
    if not split_indices["train"] or not split_indices["validation"]:
        embargo = args.history_steps + args.future_steps
        train_idx, valid_idx = chronological_split_with_embargo(all_indices, embargo=embargo)
        split_indices = {"train": train_idx, "validation": valid_idx, "test": []}
        splits = {"train": [], "validation": [], "test": []}

    for name in split_indices:
        split_indices[name] = cap_indices_by_category(
            timestamps,
            split_indices[name],
            splits.get(name, []),
            args.max_samples_per_split,
        )

    all_blocks_for_labels = blocks
    train_labels = label_indices_by_blocks(timestamps, split_indices["train"], all_blocks_for_labels)
    valid_labels = label_indices_by_blocks(timestamps, split_indices["validation"], all_blocks_for_labels)
    
    train_data = TemporalGraphDataset(
        ds,
        split_indices["train"],
        cfg,
        labels=train_labels,
        velocity_config=VelocityFieldConfig(fallback_model="empirical", constant_velocity=(0.0, 100.0)),
    )
    valid_data = TemporalGraphDataset(
        ds,
        split_indices["validation"],
        cfg,
        labels=valid_labels,
        velocity_config=VelocityFieldConfig(fallback_model="empirical", constant_velocity=(0.0, 100.0)),
    )

    if len(train_data) == 0 or len(valid_data) == 0:
        raise RuntimeError("Training and validation splits must both contain samples.")

    # Create loaders
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size, shuffle=False)

    # Device selection
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Using device: {device}")
    if args.no_graph:
        print(">>> ABLATION: --no-graph set; spatial convs receive empty edges (no message passing).")

    first = train_data[0]
    model = IonosphereSTGNN(
        input_features=first.x.size(-1),
        future_steps=first.y.size(-1),
        hidden_channels=args.hidden_channels,
        spatial_layers=args.spatial_layers,
        conv_type=args.conv_type,
        output_activation=None if args.output_activation == "none" else args.output_activation,
        residual_forecast=args.residual_forecast,
    )
    # Standardize GRU inputs from training-set statistics. Outputs stay in
    # physical TEC units so the physics-guided loss is unaffected.
    feat_mean, feat_std = compute_feature_stats(train_data)
    model.set_input_normalization(feat_mean, feat_std)
    # In absolute-field mode, warm-start the readout bias at the climatological
    # TEC mean so the model begins near the right magnitude. In residual mode the
    # delta should start near zero (pred starts at persistence), so leave it.
    if not model.residual_forecast:
        with torch.no_grad():
            model.readout[-1].bias.fill_(float(feat_mean[0]))
    model = model.to(device)
    print(f"input feature mean={[round(v, 3) for v in feat_mean.tolist()]} std={[round(v, 3) for v in feat_std.tolist()]}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    criterion = PhysicsLoss(
        lambda_physics=args.lambda_physics,
        method=args.physics_method,
        velocity_model="empirical",
        constant_velocity=(0.0, 100.0),
    )
    criterion = criterion.to(device)

    physics_scheduler = PhysicsLambdaScheduler(
        target_lambda=args.lambda_physics,
        warmup_epochs=args.lambda_warmup_epochs,
        ramp_epochs=args.lambda_ramp_epochs,
    )

    print(
        f"samples train={len(train_data)} validation={len(valid_data)} "
        f"grid={tuple(first.grid_shape.tolist())} nodes={first.x.size(0)}"
    )

    checkpoint_path = Path(args.checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        current_lambda = physics_scheduler.value(epoch)
        train_metrics = run_train_epoch(model, train_loader, optimizer, criterion, current_lambda, device, args.no_graph)
        vs = evaluate(model, valid_loader, criterion, current_lambda, device, args.no_graph)
        lr_scheduler.step()

        print(
            f"epoch={epoch + 1:03d} lambda={current_lambda:.4f} "
            f"train_total={train_metrics['total']:.4f} train_mse={train_metrics['mse']:.4f} train_phys={train_metrics['physics']:.4g} "
            f"val_quiet_mape={vs['quiet_mape']:.3f} val_active_mape={vs['active_mape']:.3f} "
            f"persist_quiet={vs['persist_quiet_mape']:.3f} persist_active={vs['persist_active_mape']:.3f} "
            f"val_mse={vs['mse']:.3f} dNedt_rms={vs['d_ne_dt_rms']:.4g} div_rms={vs['divergence_rms']:.4g} resid_rms={vs['residual_rms']:.4g} "
            f"q_n={int(vs['quiet_count'])} a_n={int(vs['active_count'])}",
            flush=True,
        )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_metrics": train_metrics,
                "val_metrics": vs,
            },
            checkpoint_path / f"checkpoint_epoch_{epoch + 1}.pt",
        )


def edges_for(data, no_graph: bool):
    """Return the edges the model should see.

    With ``no_graph`` we hand the convs an empty edge list (same device/dtype),
    so each GraphConv layer reduces to a per-node transform and no information
    flows between grid points. Everything else -- GRU, residual head, the
    grid-based physics loss -- is untouched, so this isolates exactly the graph's
    contribution.
    """

    if no_graph:
        return data.edge_index.new_empty((2, 0)), None
    return data.edge_index, data.edge_weight


def run_train_epoch(model, loader, optimizer, criterion, lambda_physics: float, device: torch.device, no_graph: bool = False) -> dict[str, float]:
    model.train()
    agg = {"total": [], "mse": [], "physics": []}
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(data.x, *edges_for(data, no_graph))
        loss, components = criterion(
            pred, data.y, data=data, lambda_physics=lambda_physics, return_components=True
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        agg["total"].append(float(loss.detach()))
        agg["mse"].append(float(components["mse"].detach()))
        agg["physics"].append(float(components["physics"].detach()))
    return {key: sum(values) / max(1, len(values)) for key, values in agg.items()}


@torch.no_grad()
def evaluate(model, loader, criterion, lambda_physics: float, device: torch.device, no_graph: bool = False) -> dict[str, float]:
    model.eval()
    metrics = stratified_metric_bucket()
    persistence = stratified_metric_bucket()
    diag = {"mse": [], "physics": [], "residual_rms": [], "divergence_rms": [], "d_ne_dt_rms": []}
    for data in loader:
        data = data.to(device)
        pred = model(data.x, *edges_for(data, no_graph))
        _, components = criterion(
            pred, data.y, data=data, lambda_physics=lambda_physics, return_components=True
        )
        for key in diag:
            diag[key].append(float(components[key].detach()))

        categories = data.interval_category
        if isinstance(categories, str):
            categories = [categories]
        batch_size = len(categories)
        num_nodes_per_graph = pred.size(0) // batch_size

        for i in range(batch_size):
            start_idx = i * num_nodes_per_graph
            end_idx = start_idx + num_nodes_per_graph
            sample_pred = pred[start_idx:end_idx]
            sample_y = data.y[start_idx:end_idx]
            sample_mask = data.loss_mask[start_idx:end_idx]
            add_metric(metrics, categories[i], masked_mape(sample_pred, sample_y, sample_mask))
            # Persistence baseline: repeat the last observed TEC frame (feature 0).
            last_frame = data.x[start_idx:end_idx, -1, 0:1].expand_as(sample_y)
            add_metric(persistence, categories[i], masked_mape(last_frame, sample_y, sample_mask))

    out = summarize_metrics(metrics)
    pers = summarize_metrics(persistence)
    out["persist_quiet_mape"] = pers["quiet_mape"]
    out["persist_active_mape"] = pers["active_mape"]
    for key, values in diag.items():
        out[key] = sum(values) / max(1, len(values))
    return out


def indices_for_blocks(
    timestamps: pd.DatetimeIndex,
    indices: list[int],
    blocks,
) -> list[int]:
    out: list[int] = []
    for idx in indices:
        ts = pd.Timestamp(timestamps[idx])
        if any(block.start <= ts < block.end for block in blocks):
            out.append(idx)
    return out


def cap_indices_by_category(
    timestamps: pd.DatetimeIndex,
    indices: list[int],
    blocks,
    max_samples: int,
) -> list[int]:
    if len(indices) <= max_samples:
        return indices
    active: list[int] = []
    quiet: list[int] = []
    for idx in indices:
        label = "quiet"
        ts = pd.Timestamp(timestamps[idx])
        for block in blocks:
            if block.start <= ts < block.end:
                label = block.category
                break
        if label == "active":
            active.append(idx)
        else:
            quiet.append(idx)

    if active and quiet and max_samples >= 2:
        half = max_samples // 2
        selected = quiet[:half] + active[: max_samples - half]
        return sorted(selected)
    return indices[:max_samples]


if __name__ == "__main__":
    main()
