"""Utilities for an ionospheric TEC ST-GNN pipeline."""

from weather_stgnn.data_ingestion import (
    GridMapping,
    TemporalSnapshotConfig,
    impute_missing_linear,
    open_xarray_dataset,
    xarray_window_to_pyg_data,
)
from weather_stgnn.data_pipeline import TemporalGraphDataset, VelocityFieldConfig
from weather_stgnn.geomagnetic_graph import GeomagneticGraphConfig, build_geomagnetic_graph
from weather_stgnn.loss import PhysicsLoss
from weather_stgnn.model import IonosphereSTGNN
from weather_stgnn.training import PhysicsLambdaScheduler

__all__ = [
    "GeomagneticGraphConfig",
    "GridMapping",
    "IonosphereSTGNN",
    "PhysicsLoss",
    "PhysicsLambdaScheduler",
    "TemporalGraphDataset",
    "TemporalSnapshotConfig",
    "VelocityFieldConfig",
    "build_geomagnetic_graph",
    "impute_missing_linear",
    "open_xarray_dataset",
    "xarray_window_to_pyg_data",
]
