import torch

from weather_stgnn.model import IonosphereSTGNN


def test_ionosphere_stgnn_output_shape_and_backward():
    num_nodes = 12
    history_steps = 4
    features = 3
    future_steps = 2
    edge_index = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [1, 2, 3, 4, 5, 6, 7, 8],
        ],
        dtype=torch.long,
    )
    edge_weight = torch.ones(edge_index.size(1))
    x = torch.randn(num_nodes, history_steps, features)
    model = IonosphereSTGNN(input_features=features, future_steps=future_steps, hidden_channels=16)

    pred = model(x, edge_index, edge_weight)
    assert tuple(pred.shape) == (num_nodes, future_steps)

    pred.mean().backward()
    assert any(param.grad is not None for param in model.parameters())
