import numpy as np

from weather_stgnn.geomagnetic_graph import GeomagneticGraphConfig, build_geomagnetic_graph, regular_lat_lon_grid


def test_geomagnetic_graph_is_sparse_directed_and_weighted():
    lat_grid, lon_grid = regular_lat_lon_grid(np.linspace(-30, 30, 5), np.linspace(-180, 120, 6))
    qd_lat = lat_grid + 8.0 * np.sin(np.deg2rad(lon_grid))
    qd_lon = lon_grid + 5.0 * np.sin(np.deg2rad(lat_grid))

    graph = build_geomagnetic_graph(
        lat_grid,
        lon_grid,
        qd_lat,
        qd_lon,
        config=GeomagneticGraphConfig(
            axial_neighbors_per_direction=1,
            cross_neighbors_per_direction=1,
            axial_step_degrees=15,
            cross_step_degrees=60,
        ),
    )

    num_nodes = lat_grid.size
    assert graph.edge_index.shape[0] == 2
    assert graph.edge_index.shape[1] < num_nodes * num_nodes
    assert graph.edge_attr.shape[0] == graph.edge_index.shape[1]
    assert graph.edge_attr.shape[1] == 7
    assert graph.node_geo.shape == (num_nodes, 2)
    assert graph.node_qd.shape == (num_nodes, 2)
    assert graph.node_pos_ecef.shape == (num_nodes, 3)

    axial_weights = graph.edge_attr[graph.edge_attr[:, 4] == 1, 0]
    cross_weights = graph.edge_attr[graph.edge_attr[:, 5] == 1, 0]
    assert axial_weights.numel() > 0
    assert cross_weights.numel() > 0
    assert axial_weights.mean() > cross_weights.mean()
