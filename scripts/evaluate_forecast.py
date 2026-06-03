#!/usr/bin/env python
"""Evaluate a trained ST-GNN checkpoint against the persistence baseline.

Two modes:
  * default: reconstruct the same event-stratified *validation* split as
    ``train.py`` (in-distribution skill).
  * ``--eval-glob PATTERN``: score *every* valid anchor in the matched files,
    e.g. a held-out storm the model never trained on (out-of-distribution).

Reports per-forecast-horizon MAPE for the model and for persistence (repeat the
last observed TEC frame), separated into quiet and active intervals. A sound
forecaster must beat persistence.
"""
from __future__ import annotations

import argparse
import glob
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
    dataset_timestamps,
    label_indices_by_blocks,
    load_jpld_raw_files,
    valid_sequential_anchor_indices,
)
from weather_stgnn.events import build_event_blocks, load_kp_event_catalog, split_event_blocks
from weather_stgnn.model import IonosphereSTGNN
from weather_stgnn.training import masked_mape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to a checkpoint_epoch_*.pt file.")
    parser.add_argument("--jpld-glob", default="data/real_subset/jpld/raw/2024/*.nc.gz", help="Files used to rebuild the in-distribution split.")
    parser.add_argument("--eval-glob", default=None, help="If set, evaluate every anchor in these files (held-out test) instead of the val split.")
    parser.add_argument("--event-catalog", default="data/real_subset/events/events.csv")
    parser.add_argument("--spatial-stride", type=int, default=5)
    parser.add_argument("--max-time-steps-per-file", type=int, default=96)
    parser.add_argument("--history-steps", type=int, default=8)
    parser.add_argument("--future-steps", type=int, default=4)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--spatial-layers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cadence-minutes", type=int, default=15)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def _indices_in_blocks(timestamps: pd.DatetimeIndex, indices: list[int], blocks) -> list[int]:
    return [i for i in indices if any(b.start <= pd.Timestamp(timestamps[i]) < b.end for b in blocks)]


def _build_blocks(timestamps, all_indices, catalog, cadence_minutes):
    blocks = build_event_blocks(
        catalog, date_start=timestamps.min(),
        date_end=timestamps.max() + pd.Timedelta(minutes=cadence_minutes),
        block_days=5, active_kp_threshold=5.0,
    )
    return [b for b in blocks if _indices_in_blocks(timestamps, all_indices, [b])]


def _make_dataset(args, files):
    ds = load_jpld_raw_files(files, spatial_stride=args.spatial_stride, max_time_steps_per_file=args.max_time_steps_per_file)
    timestamps = dataset_timestamps(ds, "nepochs")
    cfg = TemporalSnapshotConfig(
        target_var="tecmap", driver_vars=(),
        history_steps=args.history_steps, forecast_steps=args.future_steps, time_dim="nepochs",
    )
    all_indices = valid_sequential_anchor_indices(timestamps, history_steps=args.history_steps, forecast_steps=args.future_steps)
    catalog = load_kp_event_catalog(args.event_catalog)
    blocks = _build_blocks(timestamps, all_indices, catalog, args.cadence_minutes)
    return ds, timestamps, cfg, all_indices, blocks


def _evaluate(model, loader, future_steps, cadence_minutes):
    agg = {c: {"model": [[] for _ in range(future_steps)], "persist": [[] for _ in range(future_steps)]} for c in ("quiet", "active")}
    pred_min, pred_max, negatives, total = float("inf"), float("-inf"), 0, 0
    with torch.no_grad():
        for data in loader:
            pred = model(data.x, data.edge_index, data.edge_weight)
            categories = data.interval_category
            categories = [categories] if isinstance(categories, str) else categories
            num_nodes = pred.size(0) // len(categories)
            pred_min, pred_max = min(pred_min, float(pred.min())), max(pred_max, float(pred.max()))
            negatives += int((pred < 0).sum())
            total += pred.numel()
            for i, category in enumerate(categories):
                s, e = i * num_nodes, (i + 1) * num_nodes
                sp, sy, sm = pred[s:e], data.y[s:e], data.loss_mask[s:e]
                base = data.x[s:e, -1, 0:1]
                bucket = "active" if category == "active" else "quiet"
                for k in range(future_steps):
                    agg[bucket]["model"][k].append(float(masked_mape(sp[:, k:k + 1], sy[:, k:k + 1], sm[:, k:k + 1])))
                    agg[bucket]["persist"][k].append(float(masked_mape(base, sy[:, k:k + 1], sm[:, k:k + 1])))

    print(f"prediction range: [{pred_min:.2f}, {pred_max:.2f}] TECU; negative predictions: {negatives}/{total}")
    print("Per-horizon MAPE (model vs persistence):")
    for bucket in ("quiet", "active"):
        if not agg[bucket]["model"][0]:
            continue
        n_samples = len(agg[bucket]["model"][0])
        print(f"  {bucket} (n={n_samples}):")
        for k in range(future_steps):
            m = float(np.mean(agg[bucket]["model"][k]))
            p = float(np.mean(agg[bucket]["persist"][k]))
            skill = 100.0 * (p - m) / p if p > 0 else float("nan")
            print(f"    +{(k + 1) * cadence_minutes:>3}min  model={m:6.3f}%  persist={p:6.3f}%  skill={skill:+5.1f}%")


def main() -> None:
    args = parse_args()
    model = IonosphereSTGNN(input_features=1, future_steps=args.future_steps, hidden_channels=args.hidden_channels, spatial_layers=args.spatial_layers)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"loaded {args.checkpoint} (epoch {checkpoint.get('epoch', '?')})\n")

    if args.eval_glob:
        files = sorted(glob.glob(args.eval_glob))
        if not files:
            raise FileNotFoundError(f"no files matched --eval-glob {args.eval_glob!r}")
        ds, timestamps, cfg, all_indices, blocks = _make_dataset(args, files)
        eval_idx = all_indices  # held-out: score every valid anchor
        labels = label_indices_by_blocks(timestamps, eval_idx, blocks)
        print(f"HELD-OUT evaluation on {len(files)} files: {timestamps.min().date()}..{timestamps.max().date()}")
    else:
        files = sorted(glob.glob(args.jpld_glob))
        if not files:
            raise FileNotFoundError(f"no files matched --jpld-glob {args.jpld_glob!r}")
        ds, timestamps, cfg, all_indices, blocks = _make_dataset(args, files)
        splits = split_event_blocks(blocks, seed=args.seed)
        eval_idx = _indices_in_blocks(timestamps, all_indices, splits["validation"])
        labels = label_indices_by_blocks(timestamps, eval_idx, blocks)
        print("IN-DISTRIBUTION validation split")

    if not eval_idx:
        raise RuntimeError("evaluation set is empty for this data/seed")
    dataset = TemporalGraphDataset(
        ds, eval_idx, cfg, labels=labels,
        velocity_config=VelocityFieldConfig(fallback_model="empirical", constant_velocity=(0.0, 100.0)),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    print(f"samples={len(dataset)} labels={pd.Series(labels).value_counts().to_dict()}\n")
    _evaluate(model, loader, args.future_steps, args.cadence_minutes)


if __name__ == "__main__":
    main()
