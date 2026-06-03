import torch

from weather_stgnn.data_ingestion import TemporalSnapshotConfig
from weather_stgnn.data_pipeline import (
    TemporalGraphDataset,
    VelocityFieldConfig,
    dataset_timestamps,
    download_real_smoke_subset,
    load_jpld_raw_files,
    valid_sequential_anchor_indices,
)
from weather_stgnn.loss import PhysicsLoss


def test_true_real_targets_have_lower_physics_residual_than_noisy_field():
    paths, _ = download_real_smoke_subset("data/real_subset")
    ds = load_jpld_raw_files([paths[0]], spatial_stride=5, max_time_steps_per_file=12)
    timestamps = dataset_timestamps(ds, "nepochs")
    indices = valid_sequential_anchor_indices(timestamps, history_steps=3, forecast_steps=3)
    assert indices

    dataset = TemporalGraphDataset(
        ds,
        [indices[0]],
        TemporalSnapshotConfig(
            target_var="tecmap",
            driver_vars=(),
            history_steps=3,
            forecast_steps=3,
            time_dim="nepochs",
        ),
        labels=["quiet"],
        velocity_config=VelocityFieldConfig(),
    )
    data = dataset[0]
    assert tuple(data.grid_shape.tolist()) == (36, 72)
    assert data.x.size(0) == 2592

    criterion = PhysicsLoss(lambda_physics=1.0, method="grid", velocity_model="empirical")
    _, true_components = criterion(data.y, data.y, data=data, return_components=True)

    height, width = data.grid_shape.tolist()
    generator = torch.Generator().manual_seed(11)
    scale = data.y.std().clamp_min(1.0)
    noisy = data.y + 2.0 * scale * torch.randn(data.y.shape, generator=generator)
    _, noisy_components = criterion(noisy, data.y, data=data, return_components=True)

    true_physics = true_components["physics"]
    noisy_physics = noisy_components["physics"]
    diagnostics = (
        f"true={true_physics.item():.6g}, noisy={noisy_physics.item():.6g}, "
        f"true_dNe_dt={true_components['d_ne_dt_rms'].item():.6g}, "
        f"true_div={true_components['divergence_rms'].item():.6g}, "
        f"noisy_dNe_dt={noisy_components['d_ne_dt_rms'].item():.6g}, "
        f"noisy_div={noisy_components['divergence_rms'].item():.6g}"
    )
    assert true_physics < 0.75 * noisy_physics, diagnostics
