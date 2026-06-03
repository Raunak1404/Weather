from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


EARTH_RADIUS_M = 6371000.0
IONOSPHERIC_SHELL_ALTITUDE_M = 350000.0
IONOSPHERIC_SHELL_RADIUS_M = EARTH_RADIUS_M + IONOSPHERIC_SHELL_ALTITUDE_M


@dataclass(frozen=True)
class PhysicsLossConfig:
    lambda_physics: float = 1.0
    dt_seconds: float = 15.0 * 60.0
    method: str = "grid"
    velocity_model: str = "empirical"
    constant_velocity: tuple[float, float] = (0.0, 100.0)
    shell_radius_m: float = IONOSPHERIC_SHELL_RADIUS_M
    eps: float = 1e-6
    p_max: float = 0.01
    beta: float = 1e-4


class PhysicsLoss(nn.Module):
    """MSE plus a discrete plasma-continuity residual.

    Spatial derivatives are explicit discrete operators. This module does not
    use continuous coordinate autodiff for divergence on graph/grid space.
    """

    def __init__(
        self,
        lambda_physics: float = 1.0,
        dt_seconds: float = 15.0 * 60.0,
        method: str = "grid",
        velocity_model: str = "empirical",
        constant_velocity: tuple[float, float] = (0.0, 100.0),
        shell_radius_m: float = IONOSPHERIC_SHELL_RADIUS_M,
        shell_radius_km: float | None = None,
        eps: float = 1e-6,
        p_max: float = 0.01,
        beta: float = 1e-4,
    ) -> None:
        super().__init__()
        if method not in ("grid", "graph"):
            raise ValueError("method must be 'grid' or 'graph'")
        if velocity_model not in ("constant", "local_time", "empirical"):
            raise ValueError("velocity_model must be 'constant', 'local_time', or 'empirical'")
        if shell_radius_km is not None:
            shell_radius_m = shell_radius_km * 1000.0
        self.config = PhysicsLossConfig(
            lambda_physics=lambda_physics,
            dt_seconds=dt_seconds,
            method=method,
            velocity_model=velocity_model,
            constant_velocity=constant_velocity,
            shell_radius_m=shell_radius_m,
            eps=eps,
            p_max=p_max,
            beta=beta,
        )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor | None = None,
        *,
        data=None,
        node_geo: torch.Tensor | None = None,
        grid_shape: tuple[int, int] | torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
        edge_weight: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
        velocity: torch.Tensor | None = None,
        production: torch.Tensor | float | None = None,
        loss_rate: torch.Tensor | float | None = None,
        loss_mask: torch.Tensor | None = None,
        lambda_physics: float | None = None,
        return_components: bool = False,
    ):
        """Compute total loss.

        `pred` and `target` are `[num_nodes, future_steps]` or
        `[batch, num_nodes, future_steps]`. `production` and `loss_rate`, if
        supplied, are aligned to the residual shape and represent P and L.
        """

        node_geo = _coalesce(node_geo, getattr(data, "node_geo", None))
        grid_shape = _coalesce(grid_shape, getattr(data, "grid_shape", None))
        edge_index = _coalesce(edge_index, getattr(data, "edge_index", None))
        edge_weight = _coalesce(edge_weight, getattr(data, "edge_weight", None))
        edge_attr = _coalesce(edge_attr, getattr(data, "edge_attr", None))
        velocity = _coalesce(velocity, getattr(data, "velocity", None))
        loss_mask = _coalesce(loss_mask, getattr(data, "loss_mask", None))

        if grid_shape is not None:
            h, w = _parse_grid_shape(grid_shape)
            num_nodes_per_graph = h * w
        elif node_geo is not None:
            num_nodes_per_graph = node_geo.size(0)
        else:
            num_nodes_per_graph = pred.size(0)

        # Unbatch if inputs are batched via PyG DataLoader
        pred = _unbatch_tensor(pred, num_nodes_per_graph)
        target = _unbatch_tensor(target, num_nodes_per_graph)
        loss_mask = _unbatch_tensor(loss_mask, num_nodes_per_graph)
        velocity = _unbatch_velocity(velocity, num_nodes_per_graph)

        if node_geo is not None and node_geo.size(0) > num_nodes_per_graph:
            node_geo = node_geo[:num_nodes_per_graph]

        if edge_index is not None and edge_index.ndim == 2:
            if (edge_index >= num_nodes_per_graph).any():
                mask_edges = edge_index[0] < num_nodes_per_graph
                edge_index = edge_index[:, mask_edges]
                if edge_weight is not None:
                    edge_weight = edge_weight[mask_edges]
                if edge_attr is not None:
                    edge_attr = edge_attr[mask_edges]

        pred_batched_raw, squeeze_batch = _as_batched_node_time(pred)
        pred_batched = torch.nan_to_num(pred_batched_raw, nan=0.0, posinf=0.0, neginf=0.0)
        target_batched_raw = None if target is None else _as_batched_node_time(target)[0]
        target_batched = None if target_batched_raw is None else torch.nan_to_num(target_batched_raw, nan=0.0, posinf=0.0, neginf=0.0)
        if target_batched is not None and target_batched.shape != pred_batched.shape:
            raise ValueError(f"target shape {tuple(target_batched.shape)} does not match pred {tuple(pred_batched.shape)}")

        data_mask = _prepare_loss_mask(
            loss_mask=loss_mask,
            target=target_batched_raw,
            reference=pred_batched,
        )

        d_ne_dt, ne_for_flux = finite_difference_time(pred_batched, self.config.dt_seconds)
        residual_mask, flux_mask = finite_difference_time_mask(data_mask)
        ne_for_flux = ne_for_flux * flux_mask
        velocity_batched = _prepare_velocity(
            velocity=velocity,
            node_geo=node_geo,
            batch_size=pred_batched.size(0),
            num_nodes=pred_batched.size(1),
            time_steps=ne_for_flux.size(2),
            config=self.config,
            device=pred_batched.device,
            dtype=pred_batched.dtype,
        )

        if self.config.method == "grid":
            divergence, divergence_mask = grid_flux_divergence(
                ne_for_flux,
                velocity_batched,
                node_geo=node_geo,
                grid_shape=grid_shape,
                valid_mask=flux_mask,
                shell_radius_m=self.config.shell_radius_m,
                eps=self.config.eps,
                return_mask=True,
            )
        else:
            divergence, divergence_mask = graph_flux_divergence(
                ne_for_flux,
                velocity_batched,
                edge_index=edge_index,
                edge_weight=edge_weight,
                edge_attr=edge_attr,
                node_geo=node_geo,
                valid_mask=flux_mask,
                shell_radius_m=self.config.shell_radius_m,
                eps=self.config.eps,
                return_mask=True,
            )

        # Compute solar production P and loss L if not provided
        if production is None and node_geo is not None:
            target_times = getattr(data, "target_times", None)
            production = self._compute_solar_production(
                node_geo=node_geo,
                target_times=target_times,
                batch_size=pred_batched.size(0),
                time_steps=d_ne_dt.size(2),
                device=pred_batched.device,
                dtype=pred_batched.dtype,
            )

        if loss_rate is None:
            # L = beta * Ne_midpoint
            loss_rate = self.config.beta * ne_for_flux

        p_term = _align_source_term(production, d_ne_dt, "production")
        l_term = _align_source_term(loss_rate, d_ne_dt, "loss_rate")
        residual = d_ne_dt - p_term + l_term + divergence
        residual_mask = residual_mask * divergence_mask

        data_loss = pred_batched.new_zeros(())
        if target_batched is not None:
            data_loss = masked_mean((pred_batched - target_batched).square(), data_mask, eps=self.config.eps)
        residual_per_step = residual * self.config.dt_seconds
        physics_loss = masked_mean(residual_per_step.square(), residual_mask, eps=self.config.eps)
        effective_lambda = self.config.lambda_physics if lambda_physics is None else float(lambda_physics)
        total = data_loss + effective_lambda * physics_loss

        if return_components:
            components = {
                "total": total,
                "mse": data_loss,
                "physics": physics_loss,
                "lambda_physics": pred_batched.new_tensor(effective_lambda),
                "residual_rms": torch.sqrt(physics_loss + self.config.eps),
                "residual_rms_per_second": torch.sqrt(masked_mean(residual.square(), residual_mask, eps=self.config.eps) + self.config.eps),
                "d_ne_dt_rms": torch.sqrt(masked_mean(d_ne_dt.square(), residual_mask, eps=self.config.eps) + self.config.eps),
                "divergence_rms": torch.sqrt(masked_mean(divergence.square(), residual_mask, eps=self.config.eps) + self.config.eps),
                "source_rms": torch.sqrt(masked_mean(((-p_term + l_term).square()), residual_mask, eps=self.config.eps) + self.config.eps),
                "valid_fraction": data_mask.mean(),
                "physics_valid_fraction": residual_mask.mean(),
            }
            if squeeze_batch:
                components["residual"] = residual.squeeze(0)
            else:
                components["residual"] = residual
            return total, components
        return total

    def _compute_solar_production(
        self,
        node_geo: torch.Tensor,
        target_times: list[str] | None,
        batch_size: int,
        time_steps: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute solar production based on solar zenith angle."""
        if not target_times:
            target_times = ["2024-06-21T12:00:00"] * time_steps

        import math
        import pandas as pd

        time_batches = _target_time_batches(target_times, batch_size=batch_size, time_steps=time_steps)

        doy = torch.tensor(
            [[dt.dayofyear for dt in batch_times] for batch_times in time_batches],
            device=device,
            dtype=dtype,
        )
        utc_hour = torch.tensor(
            [
                [dt.hour + dt.minute / 60.0 + dt.second / 3600.0 for dt in batch_times]
                for batch_times in time_batches
            ],
            device=device,
            dtype=dtype,
        )

        delta_deg = 23.45 * torch.sin(2.0 * math.pi * (doy - 80.0) / 365.0)
        delta_rad = torch.deg2rad(delta_deg).view(batch_size, 1, -1)

        lat_deg = node_geo[:, 0].view(1, -1, 1)
        lon_deg = node_geo[:, 1].view(1, -1, 1)
        lat_rad = torch.deg2rad(lat_deg)

        utc_hour_angle_deg = (utc_hour * 15.0).view(batch_size, 1, -1)
        h_rad = torch.deg2rad(utc_hour_angle_deg + lon_deg - 180.0)

        cos_zenith = torch.sin(lat_rad) * torch.sin(delta_rad) + torch.cos(lat_rad) * torch.cos(delta_rad) * torch.cos(h_rad)
        production = self.config.p_max * torch.clamp(cos_zenith, min=0.0)
        return production


def finite_difference_time(pred: torch.Tensor, dt_seconds: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward finite difference in time and midpoint state for flux terms."""

    if pred.ndim != 3:
        raise ValueError(f"pred must be [batch, nodes, time], got {tuple(pred.shape)}")
    if pred.size(2) < 2:
        return torch.zeros_like(pred), pred

    d_ne_dt = (pred[:, :, 1:] - pred[:, :, :-1]) / dt_seconds
    ne_midpoint = 0.5 * (pred[:, :, 1:] + pred[:, :, :-1])
    return d_ne_dt, ne_midpoint


def finite_difference_time_mask(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return residual and midpoint masks aligned with forward differences."""

    if mask.ndim != 3:
        raise ValueError(f"mask must be [batch, nodes, time], got {tuple(mask.shape)}")
    mask = mask.to(dtype=torch.float32)
    if mask.size(2) < 2:
        return mask, mask
    pair_mask = mask[:, :, 1:] * mask[:, :, :-1]
    return pair_mask, pair_mask


def grid_flux_divergence(
    ne: torch.Tensor,
    velocity: torch.Tensor,
    *,
    node_geo: torch.Tensor | None,
    grid_shape: tuple[int, int] | torch.Tensor | None,
    valid_mask: torch.Tensor | None = None,
    shell_radius_m: float = IONOSPHERIC_SHELL_RADIUS_M,
    shell_radius_km: float | None = None,
    eps: float = 1e-6,
    pole_latitude_deg: float = 89.0,
    return_mask: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute spherical finite-difference divergence on a lat/lon grid.

    `lat_rad` and `lon_rad` are angular coordinates. Dividing by
    `shell_radius_m` converts those angular derivatives to physical
    meter-scale divergence at the ionospheric shell radius.
    """

    if grid_shape is None:
        raise ValueError("grid_shape is required for grid-based divergence")
    height, width = _parse_grid_shape(grid_shape)
    batch, num_nodes, time_steps = ne.shape
    if num_nodes != height * width:
        raise ValueError(f"grid_shape {height, width} does not match {num_nodes} nodes")

    if shell_radius_km is not None:
        shell_radius_m = shell_radius_km * 1000.0

    node_geo = _node_geo_or_regular(node_geo, height, width, device=ne.device, dtype=ne.dtype)
    node_geo = node_geo.to(device=ne.device, dtype=ne.dtype)

    lat_rad = torch.deg2rad(node_geo[:, 0].reshape(height, width))
    lon_rad = torch.deg2rad(node_geo[:, 1].reshape(height, width))
    cos_lat = torch.cos(lat_rad).clamp_min(eps).view(1, 1, height, width)

    if valid_mask is None:
        valid_mask = torch.ones_like(ne)
    valid_mask = valid_mask.to(device=ne.device, dtype=ne.dtype)

    ne_grid = ne.permute(0, 2, 1).reshape(batch, time_steps, height, width)
    v_lat = velocity[..., 0].permute(0, 2, 1).reshape(batch, time_steps, height, width)
    v_lon = velocity[..., 1].permute(0, 2, 1).reshape(batch, time_steps, height, width)
    valid_grid = valid_mask.permute(0, 2, 1).reshape(batch, time_steps, height, width)

    flux_lat = ne_grid * v_lat
    flux_lon = ne_grid * v_lon

    d_flux_lon = _central_diff_lon(flux_lon, lon_rad)
    d_flux_lat_cos = _finite_diff_lat(flux_lat * cos_lat, lat_rad)
    div_grid = (d_flux_lon + d_flux_lat_cos) / (shell_radius_m * cos_lat)
    divergence = div_grid.reshape(batch, time_steps, num_nodes).permute(0, 2, 1)
    if not return_mask:
        return divergence

    divergence_valid_grid = _grid_divergence_validity(valid_grid)
    # Drop near-polar rows: the 1/(R cos(lat)) metric term is singular at the
    # poles, so cos(lat) clamping there yields finite-but-meaningless values
    # that would otherwise dominate the physics residual.
    pole_lat_rad = math.radians(pole_latitude_deg)
    non_polar = (lat_rad.abs() < pole_lat_rad).view(1, 1, height, width).to(divergence_valid_grid.dtype)
    divergence_valid_grid = divergence_valid_grid * non_polar
    divergence_valid = divergence_valid_grid.reshape(batch, time_steps, num_nodes).permute(0, 2, 1)
    return divergence, divergence_valid


def graph_flux_divergence(
    ne: torch.Tensor,
    velocity: torch.Tensor,
    *,
    edge_index: torch.Tensor | None,
    edge_weight: torch.Tensor | None = None,
    edge_attr: torch.Tensor | None = None,
    node_geo: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    shell_radius_m: float = IONOSPHERIC_SHELL_RADIUS_M,
    shell_radius_km: float | None = None,
    eps: float = 1e-6,
    return_mask: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute sparse finite-volume divergence over the graph."""

    if edge_index is None:
        raise ValueError("edge_index is required for graph-based divergence")
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError(f"edge_index must be [2, edges], got {tuple(edge_index.shape)}")

    edge_index = edge_index.to(device=ne.device)
    src = edge_index[0].long()
    dst = edge_index[1].long()
    num_edges = src.numel()
    edge_weight = torch.ones(num_edges, device=ne.device, dtype=ne.dtype) if edge_weight is None else edge_weight.to(ne.device, ne.dtype)

    if shell_radius_km is not None:
        shell_radius_m = shell_radius_km * 1000.0

    if valid_mask is None:
        valid_mask = torch.ones_like(ne)
    valid_mask = valid_mask.to(device=ne.device, dtype=ne.dtype)

    # Node flux [batch, nodes, time, 2]
    flux = ne.unsqueeze(-1) * velocity
    # Edge flux [batch, edges, time, 2]
    flux_edge = 0.5 * (flux[:, src, :, :] + flux[:, dst, :, :])

    edge_unit = _edge_unit_vectors(
        edge_index=edge_index,
        edge_attr=edge_attr,
        node_geo=node_geo,
        device=ne.device,
        dtype=ne.dtype,
        eps=eps,
    )
    # projected_flux is the leaving/entering flux component along edge unit vector
    projected_flux = (flux_edge * edge_unit.view(1, num_edges, 1, 2)).sum(dim=-1)

    # Compute coordinate scaling for distance in meters
    if edge_attr is not None and edge_attr.size(-1) > 1:
        geo_distance_rad = edge_attr[:, 1].to(device=ne.device, dtype=ne.dtype)
    elif node_geo is not None:
        node_geo = node_geo.to(device=ne.device, dtype=ne.dtype)
        dlat = torch.deg2rad(node_geo[dst, 0] - node_geo[src, 0])
        dlon = torch.deg2rad(_wrapped_lon_delta(node_geo[dst, 1], node_geo[src, 1]))
        dlon = dlon * torch.cos(torch.deg2rad(node_geo[src, 0])).clamp_min(eps)
        geo_distance_rad = torch.stack([dlat, dlon], dim=-1).norm(dim=-1)
    else:
        raise ValueError("edge_attr or node_geo is required to compute edge distance")

    spatial_scale = 1.0 / (shell_radius_m * geo_distance_rad.clamp_min(eps))
    weighted_flux = projected_flux * edge_weight.view(1, num_edges, 1) * spatial_scale.view(1, num_edges, 1)

    edge_valid = valid_mask[:, src, :] * valid_mask[:, dst, :]
    weighted_flux = weighted_flux * edge_valid

    out = ne.new_zeros(ne.shape)
    # Using 0.5 because edges are typically bidirectional in the geomagnetic graph
    out.index_add_(1, src, 0.5 * weighted_flux)
    out.index_add_(1, dst, -0.5 * weighted_flux)

    if not return_mask:
        return out

    # Neighbor-aware validity: mirror grid mode by trusting a node's divergence
    # only when the node AND all of its edge-neighbors are valid. A node bordering
    # a masked neighbor has an under-counted flux balance and must be excluded.
    divergence_valid = valid_mask.clone()
    divergence_valid.index_reduce_(1, src, valid_mask[:, dst, :], "amin", include_self=True)
    divergence_valid.index_reduce_(1, dst, valid_mask[:, src, :], "amin", include_self=True)
    return out, divergence_valid


def _central_diff_lon(values: torch.Tensor, lon_rad: torch.Tensor) -> torch.Tensor:
    width = values.size(-1)
    if width == 1:
        return torch.zeros_like(values)
    dlon = _median_positive_step(lon_rad[0])
    lon_row = lon_rad[0]
    span = float(lon_row.max() - lon_row.min()) + float(dlon)
    # Only treat columns as periodic (wrap-around via roll) when the grid spans a
    # full 360 deg of longitude; otherwise the seam would fabricate a spurious
    # gradient between the first and last columns of a regional grid.
    if abs(span - 2.0 * math.pi) < 0.5 * float(dlon):
        return (torch.roll(values, shifts=-1, dims=-1) - torch.roll(values, shifts=1, dims=-1)) / (2.0 * dlon)

    out = torch.empty_like(values)
    out[..., 0] = (values[..., 1] - values[..., 0]) / dlon
    out[..., -1] = (values[..., -1] - values[..., -2]) / dlon
    if width > 2:
        out[..., 1:-1] = (values[..., 2:] - values[..., :-2]) / (2.0 * dlon)
    return out


def _finite_diff_lat(values: torch.Tensor, lat_rad: torch.Tensor) -> torch.Tensor:
    if values.size(-2) == 1:
        return torch.zeros_like(values)

    lat_rows = lat_rad[:, 0]
    out = torch.empty_like(values)
    out[:, :, 0, :] = (values[:, :, 1, :] - values[:, :, 0, :]) / (lat_rows[1] - lat_rows[0])
    out[:, :, -1, :] = (values[:, :, -1, :] - values[:, :, -2, :]) / (lat_rows[-1] - lat_rows[-2])
    if values.size(-2) > 2:
        denom = (lat_rows[2:] - lat_rows[:-2]).view(1, 1, -1, 1)
        out[:, :, 1:-1, :] = (values[:, :, 2:, :] - values[:, :, :-2, :]) / denom
    return out


def _grid_divergence_validity(valid_grid: torch.Tensor) -> torch.Tensor:
    if valid_grid.size(-1) > 1:
        lon_valid = valid_grid * torch.roll(valid_grid, shifts=-1, dims=-1) * torch.roll(valid_grid, shifts=1, dims=-1)
    else:
        lon_valid = valid_grid

    if valid_grid.size(-2) == 1:
        lat_valid = valid_grid
    else:
        lat_valid = valid_grid.clone()
        lat_valid[:, :, 0, :] = valid_grid[:, :, 0, :] * valid_grid[:, :, 1, :]
        lat_valid[:, :, -1, :] = valid_grid[:, :, -1, :] * valid_grid[:, :, -2, :]
        if valid_grid.size(-2) > 2:
            lat_valid[:, :, 1:-1, :] = (
                valid_grid[:, :, 1:-1, :]
                * valid_grid[:, :, :-2, :]
                * valid_grid[:, :, 2:, :]
            )
    return lon_valid * lat_valid


def _edge_unit_vectors(
    *,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor | None,
    node_geo: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
    eps: float,
) -> torch.Tensor:
    # Prefer geographic node coordinates so the orientation vector shares the
    # frame of the geographic velocity and the geographic edge distance. The
    # edge_attr columns 2:4 store quasi-dipole deltas, a different frame, so they
    # are only a last-resort fallback.
    if node_geo is not None:
        node_geo = node_geo.to(device=device, dtype=dtype)
        src = edge_index[0].long()
        dst = edge_index[1].long()
        dlat = torch.deg2rad(node_geo[dst, 0] - node_geo[src, 0])
        dlon = torch.deg2rad(_wrapped_lon_delta(node_geo[dst, 1], node_geo[src, 1]))
        dlon = dlon * torch.cos(torch.deg2rad(node_geo[src, 0])).clamp_min(eps)
        vec = torch.stack([dlat, dlon], dim=-1)
    elif edge_attr is not None and edge_attr.size(-1) >= 4:
        vec = edge_attr[:, 2:4].to(device=device, dtype=dtype)
    else:
        raise ValueError("edge_attr or node_geo is required to orient graph divergence")

    norm = torch.linalg.vector_norm(vec, dim=-1, keepdim=True).clamp_min(eps)
    return vec / norm


def _prepare_velocity(
    *,
    velocity: torch.Tensor | None,
    node_geo: torch.Tensor | None,
    batch_size: int,
    num_nodes: int,
    time_steps: int,
    config: PhysicsLossConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if velocity is None:
        return mock_plasma_drift_velocity(
            node_geo=node_geo,
            batch_size=batch_size,
            num_nodes=num_nodes,
            time_steps=time_steps,
            config=config,
            device=device,
            dtype=dtype,
        )

    vel = torch.nan_to_num(torch.as_tensor(velocity, device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0)
    if vel.ndim == 2:
        vel = vel.view(1, num_nodes, 1, 2).expand(batch_size, num_nodes, time_steps, 2)
    elif vel.ndim == 3:
        vel = _align_velocity_time(vel, time_steps)
        vel = vel.unsqueeze(0).expand(batch_size, num_nodes, time_steps, 2)
    elif vel.ndim == 4:
        vel = _align_velocity_time(vel, time_steps)
        vel = vel.expand(batch_size, num_nodes, time_steps, 2)
    else:
        raise ValueError(f"velocity must be [nodes, 2], [nodes, time, 2], or [batch, nodes, time, 2], got {tuple(vel.shape)}")

    if vel.shape != (batch_size, num_nodes, time_steps, 2):
        raise ValueError(f"velocity shape {tuple(vel.shape)} is not compatible with {(batch_size, num_nodes, time_steps, 2)}")
    return vel


def _align_velocity_time(velocity: torch.Tensor, time_steps: int) -> torch.Tensor:
    axis = -2
    current = velocity.size(axis)
    if current == time_steps:
        return velocity
    if current == 1:
        return velocity.expand(*velocity.shape[:-2], time_steps, velocity.size(-1))
    if current == time_steps + 1:
        return 0.5 * (
            velocity.narrow(axis, 0, time_steps)
            + velocity.narrow(axis, 1, time_steps)
        )
    if current > time_steps:
        return velocity.narrow(axis, 0, time_steps)
    raise ValueError(f"velocity has {current} time steps but {time_steps} are required")


def mock_plasma_drift_velocity(
    *,
    node_geo: torch.Tensor | None,
    batch_size: int,
    num_nodes: int,
    time_steps: int,
    config: PhysicsLossConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a deterministic baseline horizontal drift field `[v_lat, v_lon]`."""

    base_lat, base_lon = config.constant_velocity
    velocity = torch.empty((batch_size, num_nodes, time_steps, 2), device=device, dtype=dtype)
    velocity[..., 0] = base_lat
    velocity[..., 1] = base_lon

    if config.velocity_model in ("local_time", "empirical"):
        if node_geo is None:
            lon = torch.linspace(-180.0, 180.0, num_nodes, device=device, dtype=dtype)
            lat = torch.zeros_like(lon)
        else:
            geo = node_geo.to(device=device, dtype=dtype)
            lat = geo[:, 0]
            lon = geo[:, 1]
        # Advance the diurnal phase by the real elapsed fraction of a day per step.
        t_index = torch.arange(time_steps, device=device, dtype=dtype)
        phase = 2.0 * math.pi * (t_index * float(config.dt_seconds)) / 86400.0
        local_angle = torch.deg2rad(lon).view(1, num_nodes, 1) + phase.view(1, 1, time_steps)
        if config.velocity_model == "empirical":
            velocity[..., 0] = 20.0 * torch.sin(torch.deg2rad(lat)).view(1, num_nodes, 1) * torch.sin(local_angle)
            velocity[..., 1] = base_lon + 40.0 * torch.cos(local_angle)
        else:
            velocity[..., 0] = base_lon * 0.25 * torch.sin(torch.deg2rad(lat)).view(1, num_nodes, 1)
            velocity[..., 1] = base_lon * torch.cos(local_angle)
    return velocity


def _align_source_term(term: torch.Tensor | float | None, reference: torch.Tensor, name: str) -> torch.Tensor:
    if term is None:
        return torch.zeros_like(reference)
    out = torch.as_tensor(term, device=reference.device, dtype=reference.dtype)
    if out.ndim == 0:
        return out.expand_as(reference)
    if out.ndim == 1:
        out = out.view(1, -1, 1)
    elif out.ndim == 2:
        out = out.unsqueeze(0)
    elif out.ndim != 3:
        raise ValueError(f"{name} must be scalar, [nodes], [nodes, time], or [batch, nodes, time]")
    return out.expand_as(reference)


def _target_time_batches(
    target_times,
    *,
    batch_size: int,
    time_steps: int,
) -> list[list["pd.Timestamp"]]:
    import pandas as pd

    if not target_times:
        target_times = ["2024-06-21T12:00:00"] * time_steps

    is_nested = (
        isinstance(target_times, (list, tuple))
        and bool(target_times)
        and isinstance(target_times[0], (list, tuple))
    )
    raw_batches = list(target_times) if is_nested else [target_times] * batch_size
    if len(raw_batches) == 1 and batch_size > 1:
        raw_batches = raw_batches * batch_size
    if len(raw_batches) != batch_size:
        raise ValueError(f"target_times has {len(raw_batches)} batches but batch_size is {batch_size}")

    return [_align_target_times_to_residual(batch_times, time_steps=time_steps) for batch_times in raw_batches]


def _align_target_times_to_residual(target_times, *, time_steps: int) -> list["pd.Timestamp"]:
    import pandas as pd

    dts = [pd.Timestamp(t) for t in target_times]
    if len(dts) == time_steps:
        return dts
    if len(dts) > time_steps:
        return [dts[i] + (dts[i + 1] - dts[i]) / 2.0 for i in range(time_steps)]
    if len(dts) == 1:
        return dts * time_steps
    raise ValueError(f"target_times has {len(dts)} entries but at least {time_steps} are required")


def _as_batched_node_time(tensor: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if tensor.ndim == 2:
        return tensor.unsqueeze(0), True
    if tensor.ndim == 3:
        return tensor, False
    raise ValueError(f"expected [nodes, time] or [batch, nodes, time], got {tuple(tensor.shape)}")


def _prepare_loss_mask(
    *,
    loss_mask: torch.Tensor | None,
    target: torch.Tensor | None,
    reference: torch.Tensor,
) -> torch.Tensor:
    if loss_mask is None:
        mask = torch.ones_like(reference)
    else:
        mask = torch.as_tensor(loss_mask, device=reference.device, dtype=reference.dtype)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        elif mask.ndim != 3:
            raise ValueError(f"loss_mask must be [nodes, time] or [batch, nodes, time], got {tuple(mask.shape)}")
        mask = mask.expand_as(reference)

    if target is not None:
        mask = mask * torch.isfinite(target.to(device=reference.device)).to(reference.dtype)
    return mask.clamp(0.0, 1.0)


def masked_mean(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mask = mask.to(device=values.device, dtype=values.dtype)
    clean = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    denom = mask.sum().clamp_min(eps)
    return (clean * mask).sum() / denom


def _parse_grid_shape(grid_shape: tuple[int, int] | torch.Tensor) -> tuple[int, int]:
    if isinstance(grid_shape, torch.Tensor):
        values = grid_shape.detach().cpu().flatten().tolist()
        return int(values[0]), int(values[1])
    return int(grid_shape[0]), int(grid_shape[1])


def _node_geo_or_regular(
    node_geo: torch.Tensor | None,
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if node_geo is not None:
        return node_geo
    lat = torch.linspace(-90.0 + 90.0 / height, 90.0 - 90.0 / height, height, device=device, dtype=dtype)
    lon = torch.linspace(-180.0, 180.0, width + 1, device=device, dtype=dtype)[:-1]
    lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")
    return torch.stack([lat_grid.reshape(-1), lon_grid.reshape(-1)], dim=-1)


def _median_positive_step(values: torch.Tensor) -> torch.Tensor:
    diffs = torch.diff(values)
    diffs = torch.abs(diffs[torch.abs(diffs) > 0])
    if diffs.numel() == 0:
        return values.new_tensor(1.0)
    return torch.median(diffs)


def _wrapped_lon_delta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a - b + 180.0, 360.0) - 180.0


def _coalesce(value, fallback):
    return value if value is not None else fallback


def _unbatch_tensor(tensor: torch.Tensor | None, num_nodes_per_graph: int) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.ndim == 2 and tensor.size(0) % num_nodes_per_graph == 0 and tensor.size(0) > num_nodes_per_graph:
        batch_size = tensor.size(0) // num_nodes_per_graph
        return tensor.view(batch_size, num_nodes_per_graph, tensor.size(1))
    return tensor


def _unbatch_velocity(velocity: torch.Tensor | None, num_nodes_per_graph: int) -> torch.Tensor | None:
    if velocity is None:
        return None
    if velocity.ndim == 3 and velocity.size(2) == 2 and velocity.size(0) % num_nodes_per_graph == 0 and velocity.size(0) > num_nodes_per_graph:
        batch_size = velocity.size(0) // num_nodes_per_graph
        return velocity.view(batch_size, num_nodes_per_graph, velocity.size(1), 2)
    if velocity.ndim == 4 and velocity.size(1) % num_nodes_per_graph == 0 and velocity.size(1) > num_nodes_per_graph:
        batch_size = velocity.size(1) // num_nodes_per_graph
        return velocity.view(batch_size, num_nodes_per_graph, velocity.size(2), 2)
    return velocity
