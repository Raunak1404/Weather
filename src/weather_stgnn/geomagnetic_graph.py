from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from scipy.spatial import cKDTree


EARTH_RADIUS_KM = 6371.0


@dataclass(frozen=True)
class GeomagneticGraphConfig:
    """Controls quasi-dipole graph connectivity.

    The graph is directed. For every source node, the builder queries magnetic
    north/south targets for strong axial transport and magnetic east/west
    targets for weak cross-field transport.
    """

    axial_neighbors_per_direction: int = 1
    cross_neighbors_per_direction: int = 1
    axial_step_degrees: float | None = None
    cross_step_degrees: float | None = None
    axial_sigma_degrees: float = 6.0
    cross_sigma_degrees: float = 8.0
    axial_base_weight: float = 1.0
    cross_base_weight: float = 0.15
    min_edge_weight: float = 1e-3
    symmetrize_weights: bool = True
    include_self_loops: bool = False


@dataclass(frozen=True)
class GeomagneticGraph:
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    edge_weight: torch.Tensor
    node_pos_ecef: torch.Tensor
    node_geo: torch.Tensor
    node_qd: torch.Tensor


def build_geomagnetic_graph(
    lat_degrees: np.ndarray,
    lon_degrees: np.ndarray,
    qd_lat_degrees: np.ndarray | None = None,
    qd_lon_degrees: np.ndarray | None = None,
    config: GeomagneticGraphConfig | None = None,
) -> GeomagneticGraph:
    """Build a sparse directed graph from geographic and quasi-dipole grids.

    Parameters
    ----------
    lat_degrees, lon_degrees:
        Matching 1D flattened arrays or 2D grids. Flattening order is C-order,
        so a regular grid maps node_id = lat_index * n_lon + lon_index.
    qd_lat_degrees, qd_lon_degrees:
        Matching quasi-dipole coordinates. If omitted, geographic coordinates
        are used as a deterministic fallback, but production runs should pass
        real quasi-dipole coordinates.
    config:
        Connectivity and weighting controls.

    Returns
    -------
    GeomagneticGraph
        PyG-compatible `edge_index`, `edge_attr`, and `edge_weight`. Edge attr
        columns are:
        [weight, geo_distance_rad, qd_delta_lat_rad, qd_delta_lon_rad,
         is_axial, is_cross, direction_sign]
    """

    cfg = config or GeomagneticGraphConfig()
    lat = _as_flat_float_array(lat_degrees, "lat_degrees")
    lon = _wrap_longitude(_as_flat_float_array(lon_degrees, "lon_degrees"))
    if lat.shape != lon.shape:
        raise ValueError(f"lat/lon shape mismatch: {lat.shape} != {lon.shape}")

    qd_lat = lat if qd_lat_degrees is None else _as_flat_float_array(qd_lat_degrees, "qd_lat_degrees")
    qd_lon = lon if qd_lon_degrees is None else _wrap_longitude(_as_flat_float_array(qd_lon_degrees, "qd_lon_degrees"))
    if qd_lat.shape != lat.shape or qd_lon.shape != lon.shape:
        raise ValueError("quasi-dipole coordinates must match geographic grid shape")

    axial_step = cfg.axial_step_degrees or _estimate_coordinate_step(qd_lat, fallback=1.0)
    cross_step = cfg.cross_step_degrees or _estimate_longitude_step(qd_lon, fallback=1.0)

    tree = cKDTree(_qd_tree_features(qd_lat, qd_lon))
    edge_map: dict[tuple[int, int], np.ndarray] = {}

    if cfg.include_self_loops:
        for node_id in range(lat.size):
            _put_edge(edge_map, node_id, node_id, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))

    for sign in (-1.0, 1.0):
        target_lat = np.clip(qd_lat + sign * axial_step, -89.999, 89.999)
        target_lon = qd_lon
        _add_directional_edges(
            edge_map=edge_map,
            tree=tree,
            source_lat=lat,
            source_lon=lon,
            source_qd_lat=qd_lat,
            source_qd_lon=qd_lon,
            target_qd_lat=target_lat,
            target_qd_lon=target_lon,
            neighbors=cfg.axial_neighbors_per_direction,
            base_weight=cfg.axial_base_weight,
            axial_sigma=cfg.axial_sigma_degrees,
            cross_sigma=cfg.cross_sigma_degrees,
            is_axial=1.0,
            is_cross=0.0,
            direction_sign=sign,
            min_weight=cfg.min_edge_weight,
        )

    for sign in (-1.0, 1.0):
        target_lat = qd_lat
        target_lon = _wrap_longitude(qd_lon + sign * cross_step)
        _add_directional_edges(
            edge_map=edge_map,
            tree=tree,
            source_lat=lat,
            source_lon=lon,
            source_qd_lat=qd_lat,
            source_qd_lon=qd_lon,
            target_qd_lat=target_lat,
            target_qd_lon=target_lon,
            neighbors=cfg.cross_neighbors_per_direction,
            base_weight=cfg.cross_base_weight,
            axial_sigma=cfg.axial_sigma_degrees,
            cross_sigma=cfg.cross_sigma_degrees,
            is_axial=0.0,
            is_cross=1.0,
            direction_sign=sign,
            min_weight=cfg.min_edge_weight,
        )

    if not edge_map:
        raise ValueError("graph construction produced no edges")

    if cfg.symmetrize_weights:
        _symmetrize_edge_weights(edge_map)

    edge_pairs = np.asarray(list(edge_map.keys()), dtype=np.int64)
    edge_attr_np = np.asarray([edge_map[key] for key in edge_map.keys()], dtype=np.float32)

    edge_index = torch.from_numpy(edge_pairs.T).long().contiguous()
    edge_attr = torch.from_numpy(edge_attr_np)
    edge_weight = edge_attr[:, 0].contiguous()
    node_geo = torch.from_numpy(np.column_stack([lat, lon]).astype(np.float32))
    node_qd = torch.from_numpy(np.column_stack([qd_lat, qd_lon]).astype(np.float32))
    node_pos_ecef = torch.from_numpy(_lat_lon_to_ecef(lat, lon).astype(np.float32))

    return GeomagneticGraph(
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_weight=edge_weight,
        node_pos_ecef=node_pos_ecef,
        node_geo=node_geo,
        node_qd=node_qd,
    )


def regular_lat_lon_grid(lat: Iterable[float], lon: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D latitude/longitude grids with lat-major node ordering."""

    lat_arr = np.asarray(list(lat), dtype=np.float64)
    lon_arr = np.asarray(list(lon), dtype=np.float64)
    lat_grid, lon_grid = np.meshgrid(lat_arr, lon_arr, indexing="ij")
    return lat_grid, lon_grid


def _add_directional_edges(
    *,
    edge_map: dict[tuple[int, int], np.ndarray],
    tree: cKDTree,
    source_lat: np.ndarray,
    source_lon: np.ndarray,
    source_qd_lat: np.ndarray,
    source_qd_lon: np.ndarray,
    target_qd_lat: np.ndarray,
    target_qd_lon: np.ndarray,
    neighbors: int,
    base_weight: float,
    axial_sigma: float,
    cross_sigma: float,
    is_axial: float,
    is_cross: float,
    direction_sign: float,
    min_weight: float = 0.0,
) -> None:
    if neighbors <= 0:
        return

    query_points = _qd_tree_features(target_qd_lat, target_qd_lon)
    _, neighbor_idx = tree.query(query_points, k=min(neighbors + 1, source_lat.size))
    neighbor_idx = np.atleast_2d(neighbor_idx)

    for src, candidates in enumerate(neighbor_idx):
        added = 0
        for dst in np.ravel(candidates):
            dst = int(dst)
            if dst == src:
                continue
            qd_dlat = source_qd_lat[dst] - source_qd_lat[src]
            qd_dlon = _angular_delta_degrees(source_qd_lon[dst], source_qd_lon[src])
            geo_distance = _great_circle_distance_rad(source_lat[src], source_lon[src], source_lat[dst], source_lon[dst])
            anisotropic = (qd_dlat / axial_sigma) ** 2 + (qd_dlon / cross_sigma) ** 2
            # Floor the weight so a structurally-nearest neighbor cannot underflow
            # to exactly 0.0 and silently isolate a node along this direction.
            weight = float(max(base_weight * np.exp(-0.5 * anisotropic), min_weight))
            attrs = np.array(
                [
                    weight,
                    geo_distance,
                    np.deg2rad(qd_dlat),
                    np.deg2rad(qd_dlon),
                    is_axial,
                    is_cross,
                    direction_sign,
                ],
                dtype=np.float32,
            )
            _put_edge(edge_map, src, dst, attrs)
            added += 1
            if added >= neighbors:
                break


def _symmetrize_edge_weights(edge_map: dict[tuple[int, int], np.ndarray]) -> None:
    """Average the transport weight of each directed edge with its reverse.

    A discrete finite-volume divergence is only conservative when the face
    weight between two nodes is identical in both directions. `_put_edge` keeps
    the max weight seen from any query, which can leave w(i,j) != w(j,i) when a
    pair is reached as both an axial and a cross neighbor. Averaging the two
    directions restores a single symmetric face weight (the anisotropic Gaussian
    magnitude is already symmetric in the coordinate delta, so this only repairs
    the axial/cross base-weight mismatch).
    """

    for (src, dst), attrs in edge_map.items():
        reverse = edge_map.get((dst, src))
        if reverse is None:
            continue
        symmetric = 0.5 * (float(attrs[0]) + float(reverse[0]))
        attrs[0] = symmetric
        reverse[0] = symmetric


def _put_edge(edge_map: dict[tuple[int, int], np.ndarray], src: int, dst: int, attrs: np.ndarray) -> None:
    key = (int(src), int(dst))
    previous = edge_map.get(key)
    if previous is None or attrs[0] > previous[0]:
        edge_map[key] = attrs


def _qd_tree_features(qd_lat: np.ndarray, qd_lon: np.ndarray) -> np.ndarray:
    lat_rad = np.deg2rad(qd_lat)
    lon_rad = np.deg2rad(qd_lon)
    return np.column_stack(
        [
            lat_rad,
            np.cos(lat_rad) * np.sin(lon_rad),
            np.cos(lat_rad) * np.cos(lon_rad),
        ]
    )


def _lat_lon_to_ecef(lat_degrees: np.ndarray, lon_degrees: np.ndarray) -> np.ndarray:
    lat_rad = np.deg2rad(lat_degrees)
    lon_rad = np.deg2rad(lon_degrees)
    x = EARTH_RADIUS_KM * np.cos(lat_rad) * np.cos(lon_rad)
    y = EARTH_RADIUS_KM * np.cos(lat_rad) * np.sin(lon_rad)
    z = EARTH_RADIUS_KM * np.sin(lat_rad)
    return np.column_stack([x, y, z])


def _great_circle_distance_rad(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    lat1 = np.deg2rad(lat_a)
    lat2 = np.deg2rad(lat_b)
    dlat = lat2 - lat1
    dlon = np.deg2rad(_angular_delta_degrees(lon_b, lon_a))
    hav = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0))))


def _angular_delta_degrees(a: float, b: float) -> float:
    return float(((a - b + 180.0) % 360.0) - 180.0)


def _wrap_longitude(lon_degrees: np.ndarray) -> np.ndarray:
    return ((lon_degrees + 180.0) % 360.0) - 180.0


def _as_flat_float_array(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr.reshape(-1)


def _estimate_coordinate_step(values: np.ndarray, fallback: float) -> float:
    unique = np.unique(np.round(values[np.isfinite(values)], decimals=6))
    if unique.size < 2:
        return fallback
    diffs = np.diff(np.sort(unique))
    diffs = diffs[diffs > 1e-6]
    return float(np.median(diffs)) if diffs.size else fallback


def _estimate_longitude_step(values: np.ndarray, fallback: float) -> float:
    wrapped = np.sort((_wrap_longitude(values) + 360.0) % 360.0)
    if wrapped.size < 2:
        return fallback
    diffs = np.diff(wrapped)
    wrap_diff = (wrapped[0] + 360.0) - wrapped[-1]
    diffs = np.concatenate([diffs, [wrap_diff]])
    diffs = diffs[diffs > 1e-6]
    return float(np.median(diffs)) if diffs.size else fallback
