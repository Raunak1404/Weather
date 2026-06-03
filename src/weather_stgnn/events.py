from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import pandas as pd


@dataclass(frozen=True)
class EventWindow:
    event_id: str
    start: pd.Timestamp
    end: pd.Timestamp
    max_kp: float
    label: str


@dataclass(frozen=True)
class EventBlock:
    block_id: str
    start: pd.Timestamp
    end: pd.Timestamp
    category: str
    event_ids: tuple[str, ...] = ()
    max_kp: float = 0.0


def load_kp_event_catalog(path: str | Path) -> pd.DataFrame:
    """Load the Kp-threshold event catalog used for event-based splits."""

    df = pd.read_csv(path)
    required = {"Start", "End", "Duration_hours", "Max_Kp", "Max_Kp_Label", "Event_Index"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"event catalog missing required columns: {sorted(missing)}")

    out = df.copy()
    out["start"] = pd.to_datetime(out["Start"], utc=False).dt.floor("15min")
    out["end"] = out["start"] + pd.to_timedelta(out["Duration_hours"], unit="h")
    out["event_id"] = out["Event_Index"].astype(str) + "-" + out["start"].dt.strftime("%Y%m%d%H%M")
    out["max_kp"] = out["Max_Kp"].astype(float)
    out["label"] = out["Max_Kp_Label"].astype(str)
    out = out.sort_values(["event_id", "start"]).reset_index(drop=True)
    return out


def event_windows(
    catalog: pd.DataFrame,
    event_ids: list[str] | None = None,
    min_kp: float | None = None,
    labels: list[str] | None = None,
) -> list[EventWindow]:
    """Extract event windows from the normalized catalog dataframe."""

    df = catalog
    if event_ids is not None:
        df = df[df["event_id"].isin(event_ids)]
        missing = sorted(set(event_ids).difference(df["event_id"]))
        if missing:
            raise ValueError(f"event IDs not found in catalog: {missing}")
    if min_kp is not None:
        df = df[df["max_kp"] >= min_kp]
    if labels is not None:
        df = df[df["label"].isin(labels)]

    return [
        EventWindow(
            event_id=str(row.event_id),
            start=pd.Timestamp(row.start),
            end=pd.Timestamp(row.end),
            max_kp=float(row.max_kp),
            label=str(row.label),
        )
        for row in df.itertuples(index=False)
    ]


def exclusion_intervals(
    windows: list[EventWindow],
    context_steps: int,
    cadence_minutes: int = 15,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return event exclusions expanded backward by the context window."""

    context_delta = pd.Timedelta(minutes=context_steps * cadence_minutes)
    intervals = [(window.start - context_delta, window.end) for window in windows]
    return merge_intervals(intervals)


def merge_intervals(intervals: list[tuple[pd.Timestamp, pd.Timestamp]]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if not intervals:
        return []

    ordered = sorted((pd.Timestamp(start), pd.Timestamp(end)) for start, end in intervals)
    merged: list[tuple[pd.Timestamp, pd.Timestamp]] = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def timestamp_is_excluded(timestamp: pd.Timestamp, intervals: list[tuple[pd.Timestamp, pd.Timestamp]]) -> bool:
    ts = pd.Timestamp(timestamp)
    return any(start <= ts < end for start, end in intervals)


def build_event_blocks(
    catalog: pd.DataFrame,
    *,
    date_start: str | pd.Timestamp,
    date_end: str | pd.Timestamp,
    block_days: int = 5,
    active_kp_threshold: float = 5.0,
    quiet_stride_days: int | None = None,
) -> list[EventBlock]:
    """Build active storm and quiet sequential event blocks.

    Active blocks are centered on Kp-threshold events. Quiet blocks are
    non-overlapping windows that do not intersect active blocks.
    """

    start = pd.Timestamp(date_start)
    end = pd.Timestamp(date_end)
    if start >= end:
        raise ValueError("date_start must be before date_end")
    block_delta = pd.Timedelta(days=block_days)
    half_delta = block_delta / 2

    active_blocks: list[EventBlock] = []
    for window in event_windows(catalog, min_kp=active_kp_threshold):
        if window.end <= start or window.start >= end:
            continue
        center = window.start + (window.end - window.start) / 2
        block_start = max(start, center - half_delta)
        block_end = min(end, block_start + block_delta)
        block_start = max(start, block_end - block_delta)
        active_blocks.append(
            EventBlock(
                block_id=f"active-{window.event_id}",
                start=block_start,
                end=block_end,
                category="active",
                event_ids=(window.event_id,),
                max_kp=window.max_kp,
            )
        )

    active_blocks = merge_event_blocks(active_blocks)
    quiet_blocks: list[EventBlock] = []
    stride = pd.Timedelta(days=quiet_stride_days or block_days)
    cursor = start
    quiet_id = 0
    while cursor + block_delta <= end:
        candidate = EventBlock(
            block_id=f"quiet-{quiet_id:04d}",
            start=cursor,
            end=cursor + block_delta,
            category="quiet",
        )
        if not any(blocks_overlap(candidate, active) for active in active_blocks):
            quiet_blocks.append(candidate)
            quiet_id += 1
        cursor += stride

    return sorted(active_blocks + quiet_blocks, key=lambda block: (block.start, block.category, block.block_id))


def merge_event_blocks(blocks: list[EventBlock]) -> list[EventBlock]:
    if not blocks:
        return []
    ordered = sorted(blocks, key=lambda block: block.start)
    merged: list[EventBlock] = [ordered[0]]
    for block in ordered[1:]:
        prev = merged[-1]
        if block.category == prev.category and block.start <= prev.end:
            merged[-1] = EventBlock(
                block_id=prev.block_id + "+" + block.block_id,
                start=prev.start,
                end=max(prev.end, block.end),
                category=prev.category,
                event_ids=prev.event_ids + block.event_ids,
                max_kp=max(prev.max_kp, block.max_kp),
            )
        else:
            merged.append(block)
    return merged


def split_event_blocks(
    blocks: list[EventBlock],
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 7,
) -> dict[str, list[EventBlock]]:
    """Deterministically split event blocks while stratifying active/quiet labels."""

    total = train_fraction + validation_fraction + test_fraction
    if abs(total - 1.0) > 1e-6:
        raise ValueError("split fractions must sum to 1")

    rng = random.Random(seed)
    splits = {"train": [], "validation": [], "test": []}
    for category in sorted({block.category for block in blocks}):
        group = [block for block in blocks if block.category == category]
        rng.shuffle(group)
        n = len(group)
        if n == 1:
            destination = "validation" if category == "active" else "train"
            splits[destination].extend(group)
            continue
        if n == 2:
            splits["train"].append(group[0])
            splits["validation"].append(group[1])
            continue
        n_train = int(n * train_fraction)
        n_validation = int(n * validation_fraction)
        if n >= 3:
            n_train = max(1, n_train)
            n_validation = max(1, n_validation)
        n_test = n - n_train - n_validation
        if n >= 3 and n_test == 0:
            n_test = 1
            if n_train > n_validation:
                n_train -= 1
            else:
                n_validation -= 1

        splits["train"].extend(group[:n_train])
        splits["validation"].extend(group[n_train:n_train + n_validation])
        splits["test"].extend(group[n_train + n_validation:n_train + n_validation + n_test])

    for split_name in splits:
        splits[split_name] = sorted(splits[split_name], key=lambda block: block.start)
    assert_no_split_overlap(splits)
    return splits


def blocks_overlap(a: EventBlock, b: EventBlock) -> bool:
    return a.start < b.end and a.end > b.start


def assert_no_split_overlap(splits: dict[str, list[EventBlock]]) -> None:
    seen: list[tuple[str, EventBlock]] = []
    for split_name, blocks in splits.items():
        for block in blocks:
            for other_split, other in seen:
                if split_name != other_split and blocks_overlap(block, other):
                    raise ValueError(
                        f"event-block leakage between {split_name}:{block.block_id} "
                        f"and {other_split}:{other.block_id}"
                    )
            seen.append((split_name, block))
