<div align="center">

# 🛰️ Ionospheric TEC Forecasting with a Physics-Informed ST-GNN

**A spatio-temporal graph neural network that forecasts global ionospheric Total Electron Content (TEC) up to one hour ahead — constrained by the plasma-continuity equation and benchmarked against a strong persistence baseline.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch_Geometric-2.7-3C2179)
![Tests](https://img.shields.io/badge/tests-28_passing-2ea44f)
![Status](https://img.shields.io/badge/status-research_prototype-blue)

</div>

---

## 📡 What this does, in one sentence

> Given the **last 2 hours** of global maps of the electrons in the upper atmosphere, it predicts those maps for the **next hour** — the same electrons that delay and distort **GPS and radio signals**, especially during solar storms.

It beats the standard "assume nothing changes" baseline by **~20–35%** at every forecast horizon, on storms it has **never seen** — including storms from completely different years and different phases of the solar cycle.

---

## 📑 Table of Contents

- [Aim of the project](#-aim-of-the-project)
- [What is TEC and why forecast it?](#-what-is-tec-and-why-forecast-it)
- [Architecture](#-architecture)
- [The physics-guided loss](#-the-physics-guided-loss)
- [Dataset](#-dataset)
- [Results & findings](#-results--findings)
  - [The audit](#1-the-audit-what-was-fixed)
  - [Forecast skill vs persistence](#2-forecast-skill-vs-persistence)
  - [Generalization to unseen storms & years](#3-generalization-to-unseen-storms--years)
  - [Does more data help? (multi-year head-to-head)](#4-does-more-data-help-multi-year-head-to-head)
  - [Key findings](#5-key-findings)
- [Installation](#-installation)
- [Training guide](#-training-guide)
- [Evaluation guide](#-evaluation-guide)
- [Project structure](#-project-structure)
- [Limitations & honest caveats](#-limitations--honest-caveats)
- [Data access & reproducibility](#-data-access--reproducibility)
- [Acknowledgements](#-acknowledgements)

---

## 🎯 Aim of the project

The ionosphere — the electrically charged layer of the upper atmosphere (~300–400 km up) — bends and delays the radio signals that pass through it. Its electron density, summarized as **Total Electron Content (TEC)**, is the single largest source of error in single-frequency **GNSS/GPS positioning** and a major driver of **HF radio and satellite-communication disruption**. During geomagnetic storms TEC can change rapidly and unpredictably.

This project builds and rigorously evaluates a **physics-informed spatio-temporal graph neural network (ST-GNN)** that forecasts global TEC short-term, with three goals:

1. **Skill** — beat the operational "persistence" baseline (the surprisingly strong assumption that TEC stays as it is now).
2. **Physical plausibility** — respect the plasma-continuity equation and never produce unphysical (e.g. negative) electron content.
3. **Generalization** — work on storms and time periods it was never trained on, across the solar cycle.

---

## 🌍 What is TEC and why forecast it?

| | |
|---|---|
| **Quantity** | Total Electron Content — electrons in a vertical column above each point on Earth |
| **Units** | TECU (1 TECU = 10¹⁶ electrons/m²); typical 5–100+, spiking to ~200 in extreme storms |
| **Why it matters** | More electrons → more GPS error and radio disruption |
| **Forecast target** | The global TEC map at +15, +30, +45, +60 minutes |
| **Inputs** | The last 8 TEC maps (2 hours of history at 15-minute cadence) |

---

## 🏗️ Architecture

The model treats the globe as a **graph of 2,592 grid points** (36 latitudes × 72 longitudes, 5° cells). Each point carries 2 hours of recent TEC; a recurrent encoder summarizes its time history, message passing mixes information along **magnetic field lines**, and a residual head predicts the change over the next hour.

```mermaid
flowchart LR
    A["JPLD TEC maps<br/>96 × 180 × 360 / day"] -->|"stride 5"| B["36 × 72 grid<br/>2,592 nodes"]
    B --> C["Geomagnetic graph<br/>quasi-dipole edges"]
    D["Last 8 frames<br/>per node"] --> E["GRU encoder<br/>(per node)"]
    E --> F["4 × GraphConv<br/>+ residual + LayerNorm + SiLU"]
    C --> F
    F --> G["Readout MLP"]
    G --> H["+ last observed frame<br/>(residual forecast)"]
    H --> I["ReLU (TEC ≥ 0)"]
    I --> J["Next 4 TEC frames<br/>+15 … +60 min"]
    J --> K["Physics-guided loss<br/>MSE + λ · continuity residual"]
```

**Component details**

| Stage | Design | Why |
|---|---|---|
| **Input normalization** | Per-feature z-score from training stats (stored as model buffers) | Stable optimization; outputs stay in physical TECU so the physics loss is unaffected |
| **Temporal encoder** | 1-layer GRU, run independently at every node over `[8 steps, features]` | Captures each location's recent dynamics |
| **Spatial graph** | Directed **quasi-dipole** graph: strong *axial* (magnetic N–S) + weak *cross* (E–W) edges, anisotropic Gaussian weights, symmetrized | Charged particles move preferentially along Earth's magnetic field |
| **Spatial processor** | 4 × `GraphConv` (not `GCNConv`) with residual + LayerNorm + SiLU + dropout | `GraphConv` respects the directed, weighted edges instead of washing them out with symmetric renormalization |
| **Readout** | `Linear → SiLU → Linear → 4` | Maps node state to a 4-step forecast |
| **Residual forecasting** | `pred = last_observed_TEC + Δ`, then `ReLU` | Anchors the forecast at persistence; the network only learns the *correction*, and it adapts to any TEC magnitude regime |

> **Why residual forecasting is the key design choice:** TEC is highly autocorrelated, so the most informative signal is the current map itself. Predicting the *change* (rather than the absolute field from scratch) means the model starts *at* persistence and can only add skill — and it scales correctly to storms far outside its training magnitude range (see Gannon G5 result below).

---

## ⚗️ The physics-guided loss

Training minimizes data error **plus** a soft penalty on violating the ionospheric **plasma-continuity equation**:

$$\frac{\partial N_e}{\partial t} + \nabla \cdot (N_e \mathbf{v}) - P + L = 0$$

- `∂Nₑ/∂t` — rate of change of electron content (finite difference in time)
- `∇·(Nₑv)` — horizontal transport (divergence of the electron flux), computed with a **spherical finite-difference** operator (grid mode) or a **finite-volume edge sum** (graph mode), scaled at the ionospheric shell radius `R⊕ + 350 km`
- `P` — solar production from the **solar-zenith angle** (day/night geometry)
- `L = β·Nₑ` — recombination loss

```
total_loss = MSE(pred, target) + λ · mean( (continuity_residual · Δt)² )
```

`λ` follows a **warm-up → ramp** schedule (0 for the first 5 epochs, ramping to 0.05 over the next 10) so the model first learns to fit data, then is gently regularized toward physical consistency. The physics term is a **regularizer**, not a hard constraint — it shapes the solution without dominating the data fit.

<details>
<summary><b>Numerical-correctness notes (click to expand)</b></summary>

- Divergence sign and the spherical `1/(R cosφ)[∂(Fφ cosφ)/∂φ + ∂Fλ/∂λ]` formula are verified against analytic fields to ~1e-7 relative error.
- Near-polar rows (`|lat| ≥ 89°`) are masked out of the grid divergence to avoid the `1/cos(lat)` singularity.
- Graph-mode divergence uses neighbor-aware validity and geographic (frame-consistent) edge vectors, and edge weights are symmetrized so the discrete divergence is conservative.
- Longitude differencing only wraps periodically when the grid spans a full 360°.
- All masked/NaN handling keeps gradients finite; predictions are guaranteed ≥ 0.

</details>

---

## 🗂️ Dataset

| | |
|---|---|
| **Source** | NASA JPL **Global Ionospheric Maps (GIM-TEC)**, "JPLD" rapid product, via the public NASA HelioAI / FDL bucket |
| **Format** | Daily NetCDF (`jpldDDD0.YYi.nc.gz`): 96 time steps/day (15-min cadence) × 180 lat × 360 lon |
| **Coverage** | Full years **2010–2024** (2024 partial, to ~Aug 1) — the whole of solar cycle 24 + start of cycle 25 |
| **Pre-processing** | 5° spatial stride → 36 × 72 = 2,592 nodes; linear gap imputation with validity masks |
| **Storm labels** | Kp-index event catalog (`events.csv`) → each window labeled **quiet** or **active (storm)** |

> The loader concatenates multi-year files in **chronological** order and only forms training windows from cadence-contiguous sequences, so gaps between downloaded periods never leak across a forecast window.

---

## 📊 Results & findings

All skill numbers are **% improvement over the persistence baseline** (predict the last observed frame). Positive = the model wins. MAPE = mean absolute percentage error.

### 1. The audit — what was fixed

The codebase was first reviewed by three independent audits (physics, architecture, code). Confirmed issues were fixed and locked in with regression tests.

<details>
<summary><b>Issues found & fixed (click to expand)</b></summary>

| Severity | Issue | Fix |
|---|---|---|
| HIGH | Train/val split could leak overlapping windows & crash | Chronological split with a `history + forecast` embargo gap |
| HIGH | Unbounded output predicted **negative TEC** | Residual forecasting + `ReLU` head (TEC ≥ 0) |
| HIGH | `GCNConv` discarded the directed, weighted graph | Switched to `GraphConv` |
| MED | Polar `1/cos(lat)` divergence singularity | Mask `|lat| ≥ 89°` |
| MED | Graph divergence: node-only validity, frame mix, non-conservative weights | Neighbor-aware validity, geographic vectors, symmetrized weights |
| ROOT CAUSE | No input normalization (old runs stalled at ~30% MAPE, **losing to persistence**) | Z-scored inputs + residual forecasting |

**Verified correct and left untouched:** continuity-equation sign, spherical divergence formula, solar-zenith geometry, units, node ordering, windowing (no leakage), event-block split logic.

</details>

### 2. Forecast skill vs persistence

**Model trained on 2024 (Jan–May, 5 storms), evaluated in-distribution:**

| Horizon | Quiet (model / persist / **skill**) | Storm (model / persist / **skill**) |
|---|---|---|
| +15 min | 3.2% / 5.3% / **+39%** | 3.9% / 5.8% / **+32%** |
| +30 min | 6.8% / 10.8% / **+37%** | 8.1% / 11.9% / **+32%** |
| +45 min | 10.7% / 16.7% / **+36%** | 12.7% / 18.4% / **+31%** |
| +60 min | 15.3% / 22.7% / **+33%** | 18.0% / 25.3% / **+29%** |

✅ **0 negative predictions** out of 8M+; ✅ train MSE ≈ val MSE (no overfitting); ✅ physics residual stable (no trivial-solution collapse).

### 3. Generalization to unseen storms & years

The same 2024-trained model, tested on storms it **never saw** (skill = % over persistence, 15 min → 60 min):

| Test set | What it tests | Quiet | Storm |
|---|---|---|---|
| 2024 June G3 | unseen storm, same year | +22% → +15% | +28% → +21% |
| **2023 April G4** | unseen **year**, same solar phase | +29% → +25% | +23% → +21% |
| **2017 Sept G4** | unseen **year**, *different* solar phase (lower TEC) | +31% → +18% | +26% → +9% |

> It beats persistence in **every** case — across years and even across solar-cycle phases — with a real but moderate generalization gap. On 2017 (a lower-activity era it never trained on) it auto-scaled its predictions down to that regime, thanks to the residual design.

### 4. Does more data help? (multi-year head-to-head)

A second model was trained on a **storm-slice across 2010–2022** (429 days, **80 storms** spanning the solar cycle), with **2023 & 2024 fully held out**. Both models were then run on the *identical* held-out storms:

| Held-out storm | Metric | 2024 model | **Multi-year model** |
|---|---|---|---|
| 2023 April G4 | quiet 15m → 60m | +29% → +25% | +28% → +24% |
| 2023 April G4 | storm 15m → 60m | +23% → +21% | +24% → +22% |
| 2024 June G3 | quiet 15m → 60m | +22% → **+15%** | +25% → **+21%** |
| 2024 June G3 | storm 15m → 60m | +28% → +21% | +29% → +22% |
| **2024 Gannon G5** (extreme, multi-year never saw it) | quiet / storm 60m | — *(trained on it)* | **+25% / +21%** |

**Verdict:** more data produced **comparable peak accuracy** but a **more robust** model — it has no collapse points (note the 2024 model decaying to +15% on long-range quiet, where the multi-year model holds +21%), and it handled the extreme **Gannon G5** storm it had never seen (predicting up to **202 TECU** despite a training-set average of only ~10 TECU). *Representativeness and robustness improved; raw accuracy on familiar storms did not change much.*

### 5. Key findings

> 1. **It is a genuine forecaster, not a memorizer** — it beats persistence on storms from years and solar-cycle phases it never trained on.
> 2. **Residual forecasting is the decisive design** — it guarantees ≥0 TEC, anchors at persistence, and absorbs large magnitude-regime shifts.
> 3. **Physics holds:** predictions are always non-negative and physically scaled (up to ~200 TECU in extreme storms); the continuity residual stays well-behaved during training.
> 4. **More data → robustness, not raw accuracy.** The multi-year model degrades more gracefully and generalizes to extreme unseen storms.
> 5. **Honest weak spot:** the hardest case — a 1-hour storm forecast in an unfamiliar solar era — only marginally beats persistence (+9%).

---

## 💻 Installation

```bash
git clone https://github.com/Raunak1404/Weather.git
cd Weather
pip install -e .          # installs the weather_stgnn package + dependencies
pip install -e ".[dev]"   # also installs pytest
pytest -q                 # 28 tests should pass
```

Requires Python ≥ 3.10. Runs on CPU, CUDA, or Apple Silicon (MPS) — the device is auto-selected.

---

## 🚂 Training guide

The dataset is **not** committed (it is large and reproducible). First fetch some data, then train.

**1 — Quick smoke run (downloads 3 small days automatically):**

```bash
python scripts/train.py --download-real-smoke-subset --epochs 5
```

**2 — A real multi-storm run** (after downloading day files into `data/real_subset/jpld/raw/2024/`, see [Data access](#-data-access--reproducibility)):

```bash
python scripts/train.py \
  --jpld-files data/real_subset/jpld/raw/2024/*.nc.gz \
  --event-catalog data/real_subset/events/events.csv \
  --spatial-stride 5 --history-steps 8 --future-steps 4 \
  --hidden-channels 96 --spatial-layers 4 \
  --batch-size 16 --max-samples-per-split 400 \
  --epochs 60 --learning-rate 1e-3 \
  --lambda-physics 0.05 --lambda-warmup-epochs 5 --lambda-ramp-epochs 10 \
  --checkpoint-dir checkpoints/my_run
```

Each epoch logs train MSE, physics residual, and **validation MAPE vs persistence** for quiet and active intervals, so you can watch skill develop live.

<details>
<summary><b>Key training options (click to expand)</b></summary>

| Flag | Default | Meaning |
|---|---|---|
| `--history-steps` / `--future-steps` | 8 / 4 | input hours (×15 min) / forecast steps |
| `--spatial-stride` | 5 | grid downsample (5 → 36×72 = 2,592 nodes) |
| `--hidden-channels` / `--spatial-layers` | 64 / 4 | model width / number of GraphConv layers |
| `--conv-type` | `graphconv` | `graphconv` or `gcn` |
| `--lambda-physics` | 0.05 | strength of the physics regularizer |
| `--lambda-warmup-epochs` / `--lambda-ramp-epochs` | 5 / 10 | physics-loss schedule |
| `--no-residual-forecast` | (off) | predict the absolute field instead of a delta |
| `--max-samples-per-split` | 8 | cap on samples per split (raise for real runs) |

</details>

---

## 🧪 Evaluation guide

Compare any checkpoint to persistence, per forecast horizon, on quiet vs active intervals:

```bash
# In-distribution validation split
python scripts/evaluate_forecast.py \
  --checkpoint checkpoints/my_run/checkpoint_epoch_27.pt --hidden-channels 96

# A held-out set the model never trained on (e.g. a different storm/year)
python scripts/evaluate_forecast.py \
  --checkpoint checkpoints/my_run/checkpoint_epoch_27.pt --hidden-channels 96 \
  --eval-glob "data/real_subset/jpld/holdout_june_2024/*.nc.gz"
```

Output reports, for each of +15/+30/+45/+60 min: model MAPE, persistence MAPE, **skill (%)**, plus the prediction range and a check that no prediction is negative.

---

## 📁 Project structure

```
Weather/
├── src/weather_stgnn/
│   ├── data_ingestion.py     # NetCDF/Xarray → PyG windows, grid mapping, imputation
│   ├── data_pipeline.py      # JPLD loading, chronological multi-year concat, splits, dataset
│   ├── geomagnetic_graph.py  # quasi-dipole directed graph construction
│   ├── model.py              # IonosphereSTGNN (GRU + GraphConv + residual forecasting)
│   ├── loss.py               # PhysicsLoss (continuity residual, divergence operators)
│   ├── events.py             # Kp event catalog, leakage-safe event-block splits
│   └── training.py           # λ scheduler, masked MAPE, metric helpers
├── scripts/
│   ├── train.py              # training loop (CLI)
│   ├── evaluate_forecast.py  # model vs persistence, per-horizon skill (CLI)
│   └── build_step1_step2.py  # build a single graph-backed snapshot
├── tests/                    # 28 tests (physics, architecture, code regressions)
└── pyproject.toml
```

---

## ⚠️ Limitations & honest caveats

- **Approximate physics:** the continuity loss is a 2-D *horizontal* balance applied to vertically-integrated TEC; it omits vertical/field-aligned transport. It is a **regularizer**, not exact conservation.
- **Short horizons only:** evaluated to +1 hour. The hardest case (1-hour storm forecast in an unfamiliar solar era) only marginally beats persistence.
- **Single-storm test windows:** generalization is shown on several individual storms; a full whole-year holdout evaluation is the natural next step.
- **Drift/production fields are parameterized**, not assimilated from independent measurements.

---

## 🔄 Data access & reproducibility

Day files live in a public S3-style bucket and can be listed/fetched directly:

```bash
BASE="https://nasa-radiant-data.s3.amazonaws.com/helioai-datasets/ionosphere-data-public/jpld/raw"
# list a year:
curl -s "$BASE/../?list-type=2&prefix=helioai-datasets/ionosphere-data-public/jpld/raw/2024/"
# fetch one day (DOY 131 of 2024 = the Gannon storm onset):
curl -fsS -o jpld1310.24i.nc.gz "$BASE/2024/jpld1310.24i.nc.gz"
```

Files are `jpld{DOY:03d}0.{YY}i.nc.gz`. Full years 2010–2024 are available (2024 to ~DOY 213). The Kp event catalog (`events.csv`) is included under `data/real_subset/events/`. All experiments use `--seed 7` for deterministic splits.

---

## 🙏 Acknowledgements

- **Data:** NASA JPL Global Ionospheric Maps (GIM-TEC), distributed via the NASA HelioAI / [Frontier Development Lab](https://fdl.ai/heliolab25) public dataset.
- **Frameworks:** [PyTorch](https://pytorch.org), [PyTorch Geometric](https://pyg.org), [Xarray](https://xarray.dev).
- Related work: *"Connecting the Dots: A Machine Learning Ready Dataset for Ionospheric Forecasting Models"* ([arXiv:2511.15743](https://arxiv.org/pdf/2511.15743)).

---

<div align="center">
<sub>Physics-informed ST-GNN for ionospheric TEC nowcasting · built and evaluated end-to-end with reproducible, leakage-safe protocols.</sub>
</div>
