from types import SimpleNamespace

import torch

from weather_stgnn.loss import IONOSPHERIC_SHELL_RADIUS_M, PhysicsLoss


def _node_geo(height=5, width=8):
    lat = torch.linspace(-45.0, 45.0, height)
    lon = torch.linspace(-180.0, 180.0, width + 1)[:-1]
    lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")
    return torch.stack([lat_grid.reshape(-1), lon_grid.reshape(-1)], dim=-1)


def test_physics_loss_returns_scalar_with_gradients():
    height, width, future_steps = 5, 8, 3
    num_nodes = height * width
    pred = torch.randn(num_nodes, future_steps, requires_grad=True)
    target = torch.zeros_like(pred)
    loss_fn = PhysicsLoss(lambda_physics=0.25, method="grid", constant_velocity=(0.0, 0.2))

    total, components = loss_fn(
        pred,
        target,
        node_geo=_node_geo(height, width),
        grid_shape=(height, width),
        return_components=True,
    )

    assert total.ndim == 0
    assert total.requires_grad
    assert components["physics"].ndim == 0
    total.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_grid_physics_penalty_is_lower_for_smooth_constant_field():
    height, width, future_steps = 5, 8, 3
    node_geo = _node_geo(height, width)
    smooth = torch.ones(height * width, future_steps)

    lon_pattern = torch.linspace(-1.0, 1.0, width).repeat(height, 1)
    rough = (1.0 + lon_pattern.reshape(-1, 1).repeat(1, future_steps)).clone()
    loss_fn = PhysicsLoss(lambda_physics=1.0, method="grid", constant_velocity=(0.0, 1000.0), p_max=0.0, beta=0.0)

    _, smooth_components = loss_fn(
        smooth,
        smooth,
        node_geo=node_geo,
        grid_shape=(height, width),
        return_components=True,
    )
    _, rough_components = loss_fn(
        rough,
        rough,
        node_geo=node_geo,
        grid_shape=(height, width),
        return_components=True,
    )

    assert smooth_components["physics"] < rough_components["physics"]


def test_masked_nan_does_not_create_nan_gradients():
    height, width, future_steps = 5, 8, 3
    num_nodes = height * width
    pred = torch.randn(num_nodes, future_steps, requires_grad=True)
    target = torch.zeros_like(pred)
    loss_mask = torch.ones_like(pred)

    with torch.no_grad():
        pred[7, 1] = float("nan")
        target[7, 1] = float("nan")
        loss_mask[7, 1] = 0.0

    loss_fn = PhysicsLoss(lambda_physics=0.5, method="grid", constant_velocity=(0.0, 0.2))
    total = loss_fn(
        pred,
        target,
        node_geo=_node_geo(height, width),
        grid_shape=(height, width),
        loss_mask=loss_mask,
    )
    total.backward()

    assert torch.isfinite(total)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_grid_divergence_uses_ionospheric_shell_radius():
    height, width, time_steps = 5, 8, 2
    ne = torch.ones(1, height * width, time_steps)
    velocity = torch.zeros(1, height * width, time_steps, 2)
    loss_fn = PhysicsLoss(method="grid")

    assert loss_fn.config.shell_radius_m == IONOSPHERIC_SHELL_RADIUS_M
    assert loss_fn.config.shell_radius_m > 6371000.0


def test_batched_target_times_drive_per_sample_solar_production():
    data = SimpleNamespace(
        node_geo=torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
        grid_shape=torch.tensor([1, 1, 1, 1]),
        loss_mask=torch.ones(2, 2),
        target_times=[
            ["2024-06-21T12:00:00", "2024-06-21T12:15:00"],
            ["2024-06-21T00:00:00", "2024-06-21T00:15:00"],
        ],
    )
    pred = torch.zeros(2, 2, requires_grad=True)
    target = torch.zeros_like(pred)
    loss_fn = PhysicsLoss(method="grid", constant_velocity=(0.0, 0.0), beta=0.0, p_max=1.0)

    total, components = loss_fn(pred, target, data=data, return_components=True)

    assert torch.isfinite(total)
    assert components["residual"].shape == (2, 1, 1)
    assert components["residual"][0].abs().item() > components["residual"][1].abs().item()


def test_physics_loss_uses_forecast_step_scale():
    pred = torch.tensor([[0.0, 900.0]], requires_grad=True)
    target = pred.detach().clone()
    loss_fn = PhysicsLoss(
        method="grid",
        dt_seconds=900.0,
        constant_velocity=(0.0, 0.0),
        beta=0.0,
        p_max=0.0,
    )

    _, components = loss_fn(
        pred,
        target,
        node_geo=torch.tensor([[0.0, 0.0]]),
        grid_shape=(1, 1),
        return_components=True,
    )

    assert torch.allclose(components["physics"], torch.tensor(900.0**2))
    assert torch.allclose(components["residual_rms"], torch.tensor(900.0), atol=1e-3)
