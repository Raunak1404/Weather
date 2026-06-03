import pandas as pd

from weather_stgnn.events import (
    build_event_blocks,
    event_windows,
    exclusion_intervals,
    load_kp_event_catalog,
    split_event_blocks,
    timestamp_is_excluded,
)


def test_event_catalog_exclusion_intervals_expand_by_context(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text(
        "Start,End,Duration_hours,Average_Kp,Max_Kp,Max_Kp_Label,Event_Index\n"
        "2024-05-10 06:00:00,2024-05-10 09:00:00,3,6.5,7.1,G3,G3H3\n"
    )

    catalog = load_kp_event_catalog(path)
    windows = event_windows(catalog, min_kp=7.0)
    intervals = exclusion_intervals(windows, context_steps=4, cadence_minutes=15)

    assert len(windows) == 1
    assert intervals == [
        (pd.Timestamp("2024-05-10 05:00:00"), pd.Timestamp("2024-05-10 09:00:00"))
    ]
    assert timestamp_is_excluded(pd.Timestamp("2024-05-10 05:30:00"), intervals)
    assert not timestamp_is_excluded(pd.Timestamp("2024-05-10 09:00:00"), intervals)


def test_event_blocks_split_without_overlap(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text(
        "Start,End,Duration_hours,Average_Kp,Max_Kp,Max_Kp_Label,Event_Index\n"
        "2024-01-10 12:00:00,2024-01-10 18:00:00,6,5.5,6.1,G2,G2H6\n"
        "2024-02-10 12:00:00,2024-02-10 18:00:00,6,6.5,7.1,G3,G3H6\n"
        "2024-03-10 12:00:00,2024-03-10 18:00:00,6,7.5,8.1,G4,G4H6\n"
    )
    catalog = load_kp_event_catalog(path)
    blocks = build_event_blocks(
        catalog,
        date_start="2024-01-01",
        date_end="2024-04-30",
        block_days=5,
        active_kp_threshold=5.0,
    )
    splits = split_event_blocks(blocks, seed=1)

    assigned = [(name, block) for name, blocks_ in splits.items() for block in blocks_]
    assert assigned
    for i, (name_a, block_a) in enumerate(assigned):
        for name_b, block_b in assigned[i + 1:]:
            if name_a == name_b:
                continue
            assert not (block_a.start < block_b.end and block_a.end > block_b.start)
