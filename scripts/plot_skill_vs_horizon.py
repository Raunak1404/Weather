#!/usr/bin/env python
"""Aggregate multi-seed held-out evaluations and plot the skill-vs-horizon crossover.

Reads the per-horizon skill-vs-persistence numbers printed by
``scripts/evaluate_forecast.py`` (saved as text files), aggregates them as
**mean ± std across random seeds**, and renders the central figure of the
24 h-history experiment: at short horizons the 2 h-history model (``h6``) wins,
at long horizons the 24 h-history model (``h24``) wins, and they cross over
around +3-4 h.

Expected input files (one per seed × model × held-out set), produced by
evaluate_forecast.py and named with this convention::

    results/h24_history/seed{SEED}_{h6|h24}_{2023apr|june2024|2017sep}.txt

The figure averages the two solar-max storms (2023-Apr + 2024-Jun), draws one
line per history length (mean over seeds) with a ±std shaded band, and a
horizontal line at 0 (= persistence). Quiet and active intervals are two panels.

Usage::

    python scripts/plot_skill_vs_horizon.py \
        --results-dir results/h24_history \
        --out results/h24_history/skill_vs_horizon.png
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

# Held-out sets averaged into the figure (the two solar-max storms).
SOLAR_MAX_SETS = ("2023apr", "june2024")
ALL_SETS = ("2023apr", "june2024", "2017sep")
SET_LABELS = {"2023apr": "2023-Apr G4", "june2024": "2024-Jun G3", "2017sep": "2017-Sep G4"}
MODELS = ("h6", "h24")
MODEL_LABELS = {"h6": "h6 — 2 h history", "h24": "h24 — 24 h history"}
CONDITIONS = ("quiet", "active")
# Horizons highlighted in the written summary tables (minutes).
TABLE_HORIZONS = (60, 120, 180, 240, 360)

_COND_RE = re.compile(r"^\s*(quiet|active)\s*\(n=")
_SKILL_RE = re.compile(r"^\s*\+\s*(\d+)min\s+model=.*skill=\s*([+-]?\d+(?:\.\d+)?)%")


def parse_eval_file(path: Path) -> dict[str, dict[int, float]]:
    """Return {condition: {horizon_min: skill_pct}} parsed from one eval text file."""
    out: dict[str, dict[int, float]] = {"quiet": {}, "active": {}}
    condition: str | None = None
    for line in path.read_text().splitlines():
        m_cond = _COND_RE.match(line)
        if m_cond:
            condition = m_cond.group(1)
            continue
        m_skill = _SKILL_RE.match(line)
        if m_skill and condition is not None:
            out[condition][int(m_skill.group(1))] = float(m_skill.group(2))
    return out


def collect(results_dir: Path, seeds: list[int]) -> dict:
    """skill[set][model][condition][horizon] -> list of per-seed values."""
    skill: dict = {
        s: {m: {c: defaultdict(list) for c in CONDITIONS} for m in MODELS} for s in ALL_SETS
    }
    found_seeds: set[int] = set()
    for seed in seeds:
        for model in MODELS:
            for set_tag in ALL_SETS:
                path = results_dir / f"seed{seed}_{model}_{set_tag}.txt"
                if not path.exists():
                    continue
                found_seeds.add(seed)
                parsed = parse_eval_file(path)
                for cond in CONDITIONS:
                    for horizon, val in parsed[cond].items():
                        skill[set_tag][model][cond][horizon].append(val)
    if not found_seeds:
        raise FileNotFoundError(
            f"no eval files matched seed{{S}}_{{model}}_{{set}}.txt in {results_dir}"
        )
    print(f"seeds found: {sorted(found_seeds)}")
    return skill, sorted(found_seeds)


def set_averaged_curves(skill: dict, sets: tuple[str, ...]):
    """For each model/condition, return horizons and a (n_seeds, n_horizons) array
    of skill averaged over the given held-out ``sets`` (per seed)."""
    curves: dict = {}
    # Horizons present in every contributing cell (intersection keeps it rectangular).
    for model in MODELS:
        for cond in CONDITIONS:
            horizon_sets = [
                set(skill[s][model][cond].keys()) for s in sets if skill[s][model][cond]
            ]
            if not horizon_sets:
                continue
            horizons = sorted(set.intersection(*horizon_sets))
            n_seeds = min(
                len(skill[s][model][cond][horizons[0]]) for s in sets
            )
            per_seed = np.zeros((n_seeds, len(horizons)))
            for j, h in enumerate(horizons):
                # average the sets, per seed, then keep the per-seed vector
                stacked = np.array([skill[s][model][cond][h][:n_seeds] for s in sets])
                per_seed[:, j] = stacked.mean(axis=0)
            curves[(model, cond)] = (np.array(horizons), per_seed)
    return curves


def render_figure(curves: dict, out_path: Path, n_seeds: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"h6": "#1f77b4", "h24": "#d62728"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=False)

    for ax, cond in zip(axes, CONDITIONS):
        # Highlight the ~+3-4 h crossover band where the long-history model overtakes.
        ax.axvspan(3.0, 4.0, color="0.88", alpha=0.6, zorder=0)
        for model in MODELS:
            if (model, cond) not in curves:
                continue
            horizons, per_seed = curves[(model, cond)]
            x = horizons / 60.0  # minutes -> hours
            mean = per_seed.mean(axis=0)
            ax.plot(x, mean, "-o", ms=3.5, lw=2, color=colors[model], label=MODEL_LABELS[model], zorder=3)
            if per_seed.shape[0] >= 2:
                std = per_seed.std(axis=0, ddof=1)
                ax.fill_between(x, mean - std, mean + std, color=colors[model], alpha=0.18, lw=0, zorder=1)
        ax.axhline(0, color="0.35", lw=1.2, ls="--", zorder=2)
        ax.text(3.5, ax.get_ylim()[1], "crossover", ha="center", va="top",
                fontsize=8.5, color="0.45", style="italic")
        ax.text(0.02, 0.03, "0% = persistence baseline", transform=ax.transAxes,
                fontsize=8.5, color="0.35", style="italic")
        ax.set_title(f"{cond.capitalize()} intervals", fontsize=12, fontweight="bold")
        ax.set_xlabel("Forecast horizon (hours ahead)")
        ax.set_xticks([0.25, 1, 2, 3, 4, 5, 6])
        ax.set_xticklabels(["+15m", "1", "2", "3", "4", "5", "6"])
        ax.grid(True, alpha=0.25)
        ax.margins(x=0.01)
    axes[0].set_ylabel("Skill vs persistence (%)   ← worse · better →")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.98), fontsize=11)
    fig.suptitle(
        "Does a 24 h input history extend the forecast horizon? "
        f"(mean ± std over {n_seeds} seeds; avg of 2023-Apr + 2024-Jun)",
        y=1.045, fontsize=12.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"wrote {out_path}")


def _fmt(vals: list[float]) -> str:
    a = np.array(vals)
    if a.size == 0:
        return "  n/a"
    if a.size == 1:
        return f"{a[0]:+.1f}"
    return f"{a.mean():+.1f}±{a.std(ddof=1):.1f}"


def write_summary(skill: dict, seeds: list[int], out_txt: Path) -> None:
    """Write mean±std-across-seeds skill tables (per set) to a text file for the docs."""
    lines: list[str] = []
    lines.append(f"Multi-seed aggregate (seeds {seeds}); per-horizon skill vs persistence (mean±std %).")
    lines.append("+ = beats persistence. Horizons: +1h +2h +3h +4h +6h.\n")
    for set_tag in ALL_SETS:
        lines.append(f"### {SET_LABELS[set_tag]}")
        header = f"| Horizon | h6 quiet | h24 quiet | h6 active | h24 active |"
        lines.append(header)
        lines.append("|---|---|---|---|---|")
        for h in TABLE_HORIZONS:
            row = [f"+{h // 60}h"]
            row.append(_fmt(skill[set_tag]["h6"]["quiet"].get(h, [])))
            row.append(_fmt(skill[set_tag]["h24"]["quiet"].get(h, [])))
            row.append(_fmt(skill[set_tag]["h6"]["active"].get(h, [])))
            row.append(_fmt(skill[set_tag]["h24"]["active"].get(h, [])))
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    # Solar-max average (the figure's underlying numbers).
    lines.append("### Solar-max average (2023-Apr + 2024-Jun), set-averaged then mean±std over seeds")
    lines.append("| Horizon | h6 quiet | h24 quiet | h6 active | h24 active |")
    lines.append("|---|---|---|---|---|")
    for h in TABLE_HORIZONS:
        row = [f"+{h // 60}h"]
        for model, cond in (("h6", "quiet"), ("h24", "quiet"), ("h6", "active"), ("h24", "active")):
            per_seed_vals = []
            for i, _seed in enumerate(seeds):
                vals = [
                    skill[s][model][cond].get(h, [])
                    for s in SOLAR_MAX_SETS
                ]
                if all(len(v) > i for v in vals):
                    per_seed_vals.append(np.mean([v[i] for v in vals]))
            row.append(_fmt(per_seed_vals))
        lines.append("| " + " | ".join(row) + " |")
    out_txt.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_txt}")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results/h24_history")
    ap.add_argument("--out", default="results/h24_history/skill_vs_horizon.png")
    ap.add_argument("--seeds", type=int, nargs="*", default=[7, 8, 9])
    ap.add_argument("--summary-out", default="results/h24_history/seed_aggregate.md")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    skill, found_seeds = collect(results_dir, args.seeds)
    curves = set_averaged_curves(skill, SOLAR_MAX_SETS)
    render_figure(curves, Path(args.out), n_seeds=len(found_seeds))
    write_summary(skill, found_seeds, Path(args.summary_out))


if __name__ == "__main__":
    main()
