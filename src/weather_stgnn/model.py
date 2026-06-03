from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GCNConv, GraphConv


class IonosphereSTGNN(nn.Module):
    """Spatio-temporal GNN for graph-mapped ionospheric TEC forecasting.

    The temporal encoder runs independently at every spatial node over
    `[history_steps, num_features]`. Spatial message passing then mixes the
    encoded node states over the geomagnetic graph.

    Input features are standardized by registered buffers (identity by default)
    so the temporal encoder sees zero-mean/unit-variance drivers while the
    readout still emits TEC in physical units for the physics-guided loss.

    The default spatial operator is ``GraphConv`` rather than ``GCNConv``:
    the geomagnetic graph is directed and anisotropically weighted, so the
    symmetric degree-renormalization and implicit self-loops of ``GCNConv``
    would wash out the physically meaningful edge weights and double-count the
    self state alongside the explicit residual connection.

    With ``residual_forecast=True`` (default) the network predicts the change
    relative to the last observed target frame (``pred = last_TEC + delta``)
    rather than the absolute field. TEC is highly autocorrelated, so this
    anchors the forecast at persistence and lets the model spend capacity on the
    corrections (trend, advection) that actually add skill over persistence.
    """

    def __init__(
        self,
        input_features: int,
        future_steps: int,
        hidden_channels: int = 64,
        temporal_layers: int = 1,
        spatial_layers: int = 4,
        dropout: float = 0.1,
        output_activation: str | None = "relu",
        conv_type: str = "graphconv",
        residual_forecast: bool = True,
        target_feature_index: int = 0,
    ) -> None:
        super().__init__()
        if input_features <= 0:
            raise ValueError("input_features must be positive")
        if future_steps <= 0:
            raise ValueError("future_steps must be positive")
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if temporal_layers <= 0:
            raise ValueError("temporal_layers must be positive")
        if spatial_layers <= 0:
            raise ValueError("spatial_layers must be positive")
        if output_activation not in (None, "softplus", "relu"):
            raise ValueError("output_activation must be None, 'softplus', or 'relu'")
        if conv_type not in ("graphconv", "gcn"):
            raise ValueError("conv_type must be 'graphconv' or 'gcn'")
        if not 0 <= target_feature_index < input_features:
            raise ValueError("target_feature_index must index a valid input feature")

        self.input_features = input_features
        self.future_steps = future_steps
        self.hidden_channels = hidden_channels
        self.output_activation = output_activation
        self.conv_type = conv_type
        self.residual_forecast = residual_forecast
        self.target_feature_index = target_feature_index

        # Input standardization buffers (identity until set from training data).
        self.register_buffer("feature_mean", torch.zeros(input_features))
        self.register_buffer("feature_std", torch.ones(input_features))

        self.temporal_encoder = nn.GRU(
            input_size=input_features,
            hidden_size=hidden_channels,
            num_layers=temporal_layers,
            batch_first=True,
            dropout=dropout if temporal_layers > 1 else 0.0,
        )
        if conv_type == "gcn":
            self.spatial_convs = nn.ModuleList(
                [GCNConv(hidden_channels, hidden_channels) for _ in range(spatial_layers)]
            )
        else:
            # GraphConv keeps a separate self-transform and consumes edge_weight
            # without symmetric renormalization, matching the directed graph.
            self.spatial_convs = nn.ModuleList(
                [GraphConv(hidden_channels, hidden_channels, aggr="add") for _ in range(spatial_layers)]
            )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_channels) for _ in range(spatial_layers)])
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, future_steps),
        )

    @torch.no_grad()
    def set_input_normalization(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-6) -> None:
        """Set per-feature standardization statistics from training data."""

        mean = torch.as_tensor(mean, dtype=self.feature_mean.dtype).reshape(-1)
        std = torch.as_tensor(std, dtype=self.feature_std.dtype).reshape(-1)
        if mean.numel() != self.input_features or std.numel() != self.input_features:
            raise ValueError(
                f"normalization stats must have {self.input_features} entries, "
                f"got mean={mean.numel()} std={std.numel()}"
            )
        self.feature_mean.copy_(mean.to(self.feature_mean.device))
        self.feature_std.copy_(std.clamp_min(eps).to(self.feature_std.device))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict future TEC.

        Parameters
        ----------
        x:
            Node features shaped `[num_nodes, history_steps, num_features]`.
        edge_index, edge_weight:
            PyG graph connectivity from `geomagnetic_graph.py`.
        """

        if x.ndim != 3:
            raise ValueError(f"x must have shape [num_nodes, history_steps, num_features], got {tuple(x.shape)}")
        if x.size(-1) != self.input_features:
            raise ValueError(f"expected {self.input_features} input features, got {x.size(-1)}")

        # Capture the last observed target frame (raw, pre-normalization) to use
        # as the persistence anchor for residual forecasting.
        base = x[:, -1, self.target_feature_index : self.target_feature_index + 1]

        x = (x - self.feature_mean) / self.feature_std

        _, hidden = self.temporal_encoder(x)
        node_state = hidden[-1]

        for conv, norm in zip(self.spatial_convs, self.norms, strict=True):
            residual = node_state
            node_state = conv(node_state, edge_index, edge_weight)
            node_state = norm(node_state)
            node_state = torch.nn.functional.silu(node_state)
            node_state = self.dropout(node_state)
            node_state = node_state + residual

        pred = self.readout(node_state)
        if self.residual_forecast:
            pred = base + pred
        if self.output_activation == "softplus":
            pred = torch.nn.functional.softplus(pred)
        elif self.output_activation == "relu":
            pred = torch.relu(pred)
        return pred
