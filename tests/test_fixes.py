"""Regression tests for issues found in the physics/architecture/code audit."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from weather_stgnn.data_pipeline import chronological_split_with_embargo, compute_feature_stats
from weather_stgnn.data_ingestion import _resolve_anchor_index
from weather_stgnn.geomagnetic_graph import (
    GeomagneticGraphConfig,
    build_geomagnetic_graph,
    regular_lat_lon_grid,
)
from weather_stgnn.loss import grid_flux_divergence, graph_flux_divergence
from weather_stgnn.model import IonosphereSTGNN


def _grid(height: int, width: int):
    lat = torch.linspace(-89.5, 85.5, height)
    lon = torch.linspace(-180.0, 180.0, width + 1)[:-1]
    lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")
    return torch.stack([lat_grid.reshape(-1), lon_grid.reshape(-1)], dim=-1), (height, width)


# --- Model: non-negative TEC output -----------------------------------------

def test_softplus_output_is_nonnegative():
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    x = torch.randn(3, 4, 1) * 50.0  # large-magnitude inputs that easily go negative
    model = IonosphereSTGNN(input_features=1, future_steps=2, hidden_channels=8, output_activation="softplus")
    pred = model(x, edge_index)
    assert (pred >= 0).all(), "softplus output must keep TEC non-negative"


def test_default_conv_is_graphconv_and_uses_edge_weight():
    model = IonosphereSTGNN(input_features=1, future_steps=2, hidden_channels=8, dropout=0.0)
    model.eval()
    assert model.conv_type == "graphconv"
    assert model.output_activation == "relu"
    assert model.residual_forecast is True
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    x = torch.randn(2, 3, 1) + 30.0  # positive TEC so relu stays active
    out_w0 = model(x, edge_index, torch.zeros(2))
    out_w1 = model(x, edge_index, torch.ones(2))
    # GraphConv must actually consume edge_weight, so zero vs unit weights differ.
    assert not torch.allclose(out_w0, out_w1)


# --- Model: input normalization ---------------------------------------------

def test_input_normalization_changes_forward_and_defaults_identity():
    model = IonosphereSTGNN(
        input_features=1, future_steps=1, hidden_channels=8, dropout=0.0,
        output_activation=None, residual_forecast=False,
    )
    model.eval()
    assert torch.allclose(model.feature_mean, torch.zeros(1))
    assert torch.allclose(model.feature_std, torch.ones(1))
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    x = torch.randn(2, 4, 1)
    before = model(x, edge_index)
    model.set_input_normalization(torch.tensor([25.0]), torch.tensor([15.0]))
    after = model(x, edge_index)
    assert not torch.allclose(before, after)


def test_residual_forecast_anchors_on_last_frame():
    # With a zeroed readout the delta is 0, so a residual-forecast model must
    # reproduce the last observed frame exactly (i.e. start at persistence).
    model = IonosphereSTGNN(
        input_features=1, future_steps=3, hidden_channels=8, dropout=0.0,
        output_activation=None, residual_forecast=True,
    )
    model.eval()
    with torch.no_grad():
        for p in model.readout.parameters():
            p.zero_()
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    x = torch.randn(2, 4, 1) * 10.0 + 30.0
    pred = model(x, edge_index)
    base = x[:, -1, 0:1].expand(2, 3)
    assert torch.allclose(pred, base, atol=1e-5)


# --- Physics: polar singularity masked out ----------------------------------

def test_grid_divergence_masks_polar_rows():
    node_geo, grid_shape = _grid(36, 72)
    height, width = grid_shape
    ne = torch.randn(1, height * width, 2)
    velocity = torch.randn(1, height * width, 2, 2)
    _, valid = grid_flux_divergence(
        ne, velocity, node_geo=node_geo, grid_shape=grid_shape, return_mask=True
    )
    valid_grid = valid[0, :, 0].reshape(height, width)
    lat_col = node_geo[:, 0].reshape(height, width)[:, 0]
    polar_rows = lat_col.abs() >= 89.0
    assert polar_rows.any(), "test grid should include a near-polar row"
    assert valid_grid[polar_rows].sum() == 0, "near-polar rows must be invalidated"
    assert valid_grid[~polar_rows].sum() > 0, "non-polar interior must stay valid"


# --- Physics: graph divergence neighbor-aware validity ----------------------

def test_graph_divergence_validity_is_neighbor_aware():
    # line graph 0-1-2-3 (bidirectional)
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=torch.long)
    node_geo = torch.tensor([[0.0, 0.0], [0.0, 5.0], [0.0, 10.0], [0.0, 15.0]])
    ne = torch.ones(1, 4, 2)
    velocity = torch.ones(1, 4, 2, 2)
    valid_mask = torch.ones(1, 4, 2)
    valid_mask[0, 1, :] = 0.0  # node 1 invalid
    _, valid = graph_flux_divergence(
        ne, velocity, edge_index=edge_index, node_geo=node_geo, valid_mask=valid_mask, return_mask=True
    )
    # node 1 invalid -> its neighbors 0 and 2 must also be invalidated; node 3 stays valid
    assert valid[0, 0, 0] == 0.0
    assert valid[0, 1, 0] == 0.0
    assert valid[0, 2, 0] == 0.0
    assert valid[0, 3, 0] == 1.0


# --- Graph: symmetric weights and no dead edges -----------------------------

def test_edge_weights_are_symmetric_and_floored():
    lat = np.linspace(-60.0, 60.0, 9)
    lon = np.linspace(-180.0, 180.0, 12, endpoint=False)
    lat_grid, lon_grid = regular_lat_lon_grid(lat, lon)
    # quasi-dipole coords offset from geographic so axial/cross can disagree
    qd_lat = lat_grid + 5.0 * np.sin(np.deg2rad(lon_grid))
    qd_lon = lon_grid + 5.0 * np.sin(np.deg2rad(lat_grid))
    cfg = GeomagneticGraphConfig(min_edge_weight=1e-3, symmetrize_weights=True)
    graph = build_geomagnetic_graph(lat_grid, lon_grid, qd_lat, qd_lon, config=cfg)

    assert float(graph.edge_weight.min()) >= 1e-3 - 1e-9, "weights must be floored, no dead edges"

    weight_of = {
        (int(s), int(d)): float(w)
        for (s, d), w in zip(graph.edge_index.t().tolist(), graph.edge_weight.tolist())
    }
    checked = 0
    for (s, d), w in weight_of.items():
        if (d, s) in weight_of:
            assert abs(w - weight_of[(d, s)]) < 1e-6, f"weight {s}->{d} not symmetric"
            checked += 1
    assert checked > 0, "expected at least one bidirectional pair to check"


# --- Split: chronological embargo prevents window overlap -------------------

def test_chronological_split_embargo_prevents_overlap():
    indices = list(range(100))  # fully contiguous anchors
    history, forecast = 4, 2
    embargo = history + forecast
    train, valid = chronological_split_with_embargo(indices, embargo=embargo)
    assert train and valid
    assert set(train).isdisjoint(valid)
    gap = min(valid) - max(train)
    assert gap >= embargo, f"embargo gap {gap} < required {embargo}"
    # No validation context window may overlap any training target window.
    last_train_target_end = max(train) + forecast
    first_valid_context_start = min(valid) - history + 1
    assert first_valid_context_start > last_train_target_end


def test_chronological_split_handles_tiny_sets():
    train, valid = chronological_split_with_embargo([0, 1, 2, 3], embargo=6)
    assert train and valid
    assert set(train).isdisjoint(valid)


# --- Feature stats ignore imputed (masked) values ---------------------------

def test_compute_feature_stats_ignores_masked_values():
    class _DS:
        def __init__(self, samples):
            self.samples = samples

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, i):
            return self.samples[i]

    class _Sample:
        def __init__(self, x, mask):
            self.x = x
            self.input_mask = mask

    # feature value 10 everywhere valid; a masked entry holds a wild 0 that must be ignored
    x = torch.full((3, 2, 1), 10.0)
    mask = torch.ones(3, 2, 1)
    x[0, 0, 0] = 0.0
    mask[0, 0, 0] = 0.0
    mean, std = compute_feature_stats(_DS([_Sample(x, mask)]))
    assert torch.allclose(mean, torch.tensor([10.0]), atol=1e-5)
    assert float(std) > 0.0  # degenerate (zero-variance) std is floored, never zero


# --- Anchor resolver fails loudly on missing inputs -------------------------

def test_resolve_anchor_requires_an_anchor():
    coord = torch.arange(10)
    with pytest.raises(ValueError):
        _resolve_anchor_index(coord, time_index=None, anchor_time=None)
