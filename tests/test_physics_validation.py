import torch
import numpy as np
import math
import pandas as pd
from weather_stgnn.loss import PhysicsLoss, grid_flux_divergence, graph_flux_divergence
from weather_stgnn.geomagnetic_graph import build_geomagnetic_graph, regular_lat_lon_grid


def _get_test_grid(height=18, width=36):
    lat = torch.linspace(-45.0, 45.0, height)
    lon = torch.linspace(-180.0, 180.0, width + 1)[:-1]
    lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")
    return torch.stack([lat_grid.reshape(-1), lon_grid.reshape(-1)], dim=-1), (height, width)


def test_analytical_divergence_grid():
    """Verify grid_flux_divergence against an analytical spherical divergence solution.

    Field: F_lat = sin(lat), F_lon = cos(lon)
    Density: Ne = 1.0 (constant)
    Analytical Div: [cos(2*lat) - sin(lon)] / [R * cos(lat)]
    """
    node_geo, grid_shape = _get_test_grid(36, 72)
    height, width = grid_shape
    num_nodes = height * width
    time_steps = 2
    
    # R in meters
    R = 6721000.0

    ne = torch.ones(1, num_nodes, time_steps)
    
    lat_rad = torch.deg2rad(node_geo[:, 0])
    lon_rad = torch.deg2rad(node_geo[:, 1])

    # F_lat = sin(lat), F_lon = cos(lon)
    velocity = torch.zeros(1, num_nodes, time_steps, 2)
    velocity[0, :, :, 0] = torch.sin(lat_rad).unsqueeze(-1)
    velocity[0, :, :, 1] = torch.cos(lon_rad).unsqueeze(-1)

    # Compute numerical divergence
    div_num = grid_flux_divergence(
        ne,
        velocity,
        node_geo=node_geo,
        grid_shape=grid_shape,
        shell_radius_m=R,
    ) # [1, num_nodes, time_steps]

    # Analytical divergence:
    # d(F_lat * cos(lat))/dlat = d(sin(lat)*cos(lat))/dlat = d(0.5 * sin(2*lat))/dlat = cos(2*lat)
    # d(F_lon)/dlon = -sin(lon)
    # div = [cos(2*lat) - sin(lon)] / [R * cos(lat)]
    div_anal = (torch.cos(2.0 * lat_rad) - torch.sin(lon_rad)) / (R * torch.cos(lat_rad))
    div_anal = div_anal.view(1, num_nodes, 1).expand_as(div_num)

    # Exclude boundary rows (lat indices 0 and -1) from comparison because central differences at the borders
    # fall back to one-sided differences which have lower accuracy.
    div_num_grid = div_num[0, :, 0].reshape(height, width)
    div_anal_grid = div_anal[0, :, 0].reshape(height, width)

    interior_num = div_num_grid[1:-1, :]
    interior_anal = div_anal_grid[1:-1, :]

    # Verify that the numerical divergence is extremely close to the analytical one
    max_error = torch.max(torch.abs(interior_num - interior_anal))
    mean_error = torch.mean(torch.abs(interior_num - interior_anal))
    
    # Relate error to analytical magnitude
    anal_std = torch.std(interior_anal)
    
    assert max_error < 0.05 * anal_std, f"Max error {max_error:.4g} is too large relative to field variation {anal_std:.4g}"
    assert mean_error < 0.01 * anal_std, f"Mean error {mean_error:.4g} is too large"


def test_analytical_divergence_graph():
    """Verify graph_flux_divergence matches grid_flux_divergence on a regular grid."""
    node_geo, grid_shape = _get_test_grid(18, 36)
    height, width = grid_shape
    num_nodes = height * width
    time_steps = 2
    R = 6721000.0

    ne = torch.ones(1, num_nodes, time_steps)
    lat_rad = torch.deg2rad(node_geo[:, 0])
    lon_rad = torch.deg2rad(node_geo[:, 1])

    velocity = torch.zeros(1, num_nodes, time_steps, 2)
    velocity[0, :, :, 0] = torch.sin(lat_rad).unsqueeze(-1)
    velocity[0, :, :, 1] = torch.cos(lon_rad).unsqueeze(-1)

    # Construct regular grid graph connectivity
    lat_arr = np.linspace(-45.0, 45.0, height)
    lon_arr = np.linspace(-180.0, 180.0, width, endpoint=False)
    lat_grid, lon_grid = regular_lat_lon_grid(lat_arr, lon_arr)
    
    from weather_stgnn.geomagnetic_graph import GeomagneticGraphConfig
    flat_config = GeomagneticGraphConfig(
        axial_base_weight=1.0,
        cross_base_weight=0.15,
        axial_sigma_degrees=1000.0,
        cross_sigma_degrees=1000.0,
    )
    graph = build_geomagnetic_graph(
        lat_grid,
        lon_grid,
        config=flat_config
    )

    div_grid = grid_flux_divergence(
        ne,
        velocity,
        node_geo=node_geo,
        grid_shape=grid_shape,
        shell_radius_m=R,
    )

    div_graph = graph_flux_divergence(
        ne,
        velocity,
        edge_index=graph.edge_index,
        edge_weight=graph.edge_weight,
        edge_attr=graph.edge_attr,
        node_geo=node_geo,
        shell_radius_m=R,
    )

    # Since the graph has anisotropic weights (axial=1.0, cross=0.15),
    # let's rebuild the graph with isotropic weights (axial=1.0, cross=1.0) for validation
    isotropic_config = GeomagneticGraphConfig(
        axial_base_weight=1.0,
        cross_base_weight=1.0,
        axial_sigma_degrees=1000.0,
        cross_sigma_degrees=1000.0,
    )
    graph_iso = build_geomagnetic_graph(
        lat_grid,
        lon_grid,
        config=isotropic_config
    )

    div_graph_iso = graph_flux_divergence(
        ne,
        velocity,
        edge_index=graph_iso.edge_index,
        edge_weight=graph_iso.edge_weight,
        edge_attr=graph_iso.edge_attr,
        node_geo=node_geo,
        shell_radius_m=R,
    )

    # Exclude boundary rows
    dg_grid = div_grid[0, :, 0].reshape(height, width)[1:-1, :]
    dg_graph_iso = div_graph_iso[0, :, 0].reshape(height, width)[1:-1, :]

    # Verify high correlation and similar magnitude
    correlation = np.corrcoef(dg_grid.flatten().numpy(), dg_graph_iso.flatten().numpy())[0, 1]
    assert correlation > 0.95, f"Correlation {correlation:.4f} between grid and graph divergence is too low"

    ratio = torch.mean(torch.abs(dg_graph_iso)) / torch.mean(torch.abs(dg_grid))
    assert 0.8 < ratio < 1.2, f"Magnitude ratio {ratio:.4g} is not close to 1"


def test_conservation_zero_velocity():
    """Verify that zero velocity results in exactly zero divergence."""
    node_geo, grid_shape = _get_test_grid(5, 8)
    num_nodes = node_geo.size(0)
    ne = torch.randn(1, num_nodes, 2)
    velocity = torch.zeros(1, num_nodes, 2, 2)

    div_grid = grid_flux_divergence(ne, velocity, node_geo=node_geo, grid_shape=grid_shape)
    assert torch.allclose(div_grid, torch.zeros_like(div_grid), atol=1e-7)


def test_batch_loss_and_gradient_consistency():
    """Verify that batched loss and gradients are identical to individual ones."""
    node_geo, grid_shape = _get_test_grid(5, 8)
    num_nodes = node_geo.size(0)
    future_steps = 2
    
    # Construct a simple model
    from weather_stgnn.model import IonosphereSTGNN
    model = IonosphereSTGNN(input_features=1, future_steps=future_steps, hidden_channels=8, spatial_layers=2, dropout=0.0)
    model.eval() # Deactivate batch norm or dropout stochasticity for math check
    criterion = PhysicsLoss(lambda_physics=0.5, method="grid", constant_velocity=(0.0, 10.0))

    # Single-sample inputs
    x1 = torch.randn(num_nodes, 4, 1)
    y1 = torch.randn(num_nodes, future_steps)
    x2 = torch.randn(num_nodes, 4, 1)
    y2 = torch.randn(num_nodes, future_steps)

    # Batched inputs (PyG style stack along node dimension)
    x_batch = torch.cat([x1, x2], dim=0) # [2 * num_nodes, 4, 1]
    y_batch = torch.cat([y1, y2], dim=0) # [2 * num_nodes, future_steps]

    # Dummy edge index for batched and individual
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    edge_index_batch = torch.cat([edge_index, edge_index + num_nodes], dim=1)

    # Run batched pass
    model.zero_grad()
    pred_batch = model(x_batch, edge_index_batch)
    loss_batch = criterion(pred_batch, y_batch, node_geo=torch.cat([node_geo, node_geo], dim=0), grid_shape=grid_shape)
    loss_batch.backward()
    grads_batch = [p.grad.clone() for p in model.parameters() if p.grad is not None]

    # Run individual passes
    model.zero_grad()
    pred1 = model(x1, edge_index)
    loss1 = criterion(pred1, y1, node_geo=node_geo, grid_shape=grid_shape)
    
    pred2 = model(x2, edge_index)
    loss2 = criterion(pred2, y2, node_geo=node_geo, grid_shape=grid_shape)
    
    loss_indiv = (loss1 + loss2) / 2.0
    loss_indiv.backward()
    grads_indiv = [p.grad.clone() for p in model.parameters() if p.grad is not None]

    # Assert loss and gradients are equal
    assert torch.allclose(loss_batch, loss_indiv, rtol=1e-5, atol=1e-6)
    for g_batch, g_indiv in zip(grads_batch, grads_indiv):
        assert torch.allclose(g_batch, g_indiv, rtol=1e-5, atol=1e-6)
