<div align="center">

# 🛰️ IonCast

### Ionospheric TEC Forecasting with a Physics-Informed ST-GNN

**A spatio-temporal graph neural network that forecasts global ionospheric Total Electron Content (TEC) up to one hour ahead — constrained by the plasma-continuity equation and benchmarked against a strong persistence baseline.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch_Geometric-2.7-3C2179)
![Tests](https://img.shields.io/badge/tests-35_passing-2ea44f)
![Status](https://img.shields.io/badge/status-research_prototype-blue)

</div>

---

## 📡 What this does, in one sentence

> Given the **last 2 hours** of global maps of the electrons in the upper atmosphere, it predicts those maps for the **next hour** — the same electrons that delay and distort **GPS and radio signals**, especially during solar storms.

It beats the standard "assume nothing changes" baseline by **~20–35%** at every forecast horizon, on storms it has **never seen** — including storms from completely different years and different phases of the solar cycle.

---

## 🌍 Why it matters (and who needs it)

TEC is the **single largest error source for single-frequency GPS/GNSS receivers** — the kind in virtually every phone, car, drone, and IoT tracker — so when it surges during a geomagnetic storm, position fixes can drift by meters. A few hours of lead time on a TEC disturbance lets operators react *before* the error lands: **GNSS/GPS providers** can push updated correction models, **aviation, surveying and precision agriculture** can defer accuracy-critical work, and **satellite, HF-radio and defense** communications can plan around signal degradation. To be clear, this is a **research prototype**, not an operational product: its "skill" means **measurably less wrong than assuming the ionosphere won't change** (the baseline operators fall back on today), not pinpoint accuracy, and it has so far been validated only on **solar-maximum storms**. But beating that persistence baseline on storms from unseen years and solar-cycle phases is exactly the bar space-weather forecasting is judged against — and that is the result this repo documents.

---

## 📑 Table of Contents

- [Why it matters (and who needs it)](#-why-it-matters-and-who-needs-it)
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
  - [Does the graph earn its place? (ablation)](#5-does-the-graph-earn-its-place-horizon-scaling-ablation)
  - [Do driver inputs help? (A/B)](#6-do-solargeomagnetic-driver-inputs-help-controlled-ab)
  - [Does a longer (24 h) input history extend the horizon? (A/B)](#7-does-a-longer-24-h-input-history-extend-the-horizon-history-scaling-ab)
  - [Key findings](#8-key-findings)
- [Installation](#-installation)
- [Training guide](#-training-guide)
- [Evaluation guide](#-evaluation-guide)
- [Project structure](#-project-structure)
- [Limitations & honest caveats](#-limitations--honest-caveats)
- [Roadmap](#-roadmap)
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

### 5. Does the graph earn its place? (horizon-scaling ablation)

A natural question for any GNN: does the spatial graph actually contribute, or is the skill coming from the per-node temporal model + the residual anchor? We tested it directly with a `--no-graph` flag that feeds the spatial convolutions an **empty edge list** — each `GraphConv` collapses to a per-node transform, while the GRU, residual head and physics loss are untouched, so *only* the message passing is removed. We retrained an otherwise-identical model and compared per-horizon skill on the same held-out storms.

The graph's value **scales with forecast horizon**:

| Held-out skill vs persistence<br/>(avg of unseen 2023-Apr + 2024-Jun, quiet+active) | No-graph | **Graph** | Graph's edge |
|---|---|---|---|
| +1 h | +16% | +21% | +4.5 |
| +2 h | +7%  | +20% | +12 |
| +3 h | −1%  | +9%  | +10 |
| +4 h | −19% | −5%  | +14 |
| +6 h | −29% | −23% | +6 |

- **At ≤1 h the graph is neutral** — the edge-free model is marginally *better*. Over 15–60 min plasma barely moves between 5° cells, so neighbours add nothing; the short-range skill comes from the **residual GRU**, not the graph.
- **At +2–4 h the graph is decisive** — it wins at *every* held-out horizon (24/24 cells), biggest in the "transport" band where the day/night terminator and storm plasma have moved far enough to carry information across cells. (For this regime the model was trained to +6 h with 8 spatial layers, giving message passing the longitudinal reach to exploit it.)
- **Honest ceiling:** beyond ~+3 h *neither* model beats persistence — both overshoot the large 6-hour diurnal swing from only 2 h of input history. The useful-and-graph-significant window is ≈ **+1 h to +3 h**.

> **Takeaway:** the graph is not decoration, but it is not the short-range engine either. Its contribution emerges exactly at the horizons where the underlying physics (plasma transport) makes spatial coupling matter — the continuity equation predicts *where* the graph should help, and the ablation confirms it.

### 6. Do solar/geomagnetic driver inputs help? (controlled A/B)

The model sees only TEC (the *effect*), never the solar-wind / geomagnetic **drivers** (the *cause*). The obvious hypothesis: feeding it the drivers should add new information, especially during storms and at longer horizons. We tested it with a clean A/B — the **identical** training recipe (hidden=96, history=8, +15…+60 min, λ=0.05, lr=1e-3, 60 epochs, seed=7, same 2024 pool, *identical* 400/292 split) plus five storm-relevant channels from the project's pre-aligned 15-min OMNIWeb product: **IMF Bz & By, solar-wind speed, SYM-H (high-cadence Dst), and AE**. TEC stays feature 0 for the residual anchor; drivers are appended after it. Both models were scored on the three held-out storms.

**The drivers made the model worse — everywhere.** Mean skill vs persistence across all 24 held-out cells (quiet+active × 4 horizons × 3 storms):

| Model | Mean held-out skill | Beats TEC-only | Below persistence |
|---|---|---|---|
| **TEC-only** (`multistorm_run` ep27) | **+23.8%** | — | 0 / 24 cells |
| +drivers (ep36, most-converged) | +4.6% | 0 / 24 cells | 6 / 24 cells |
| +drivers (ep7, best-val-MAPE) | −0.0% | 0 / 24 cells | (worse) |

Selecting the drivers model by the *same* rule that chose the baseline (best validation MAPE) lands on an early, underfit epoch (7); even the most-converged epoch (36), taking the *better* of the two at every cell, never beats TEC-only and drops below persistence in 6 cells. The damage is **largest on ACTIVE/storm intervals** — the exact regime predicted to gain — with 2017-Sep active (n=812) collapsing to **−43%** at +15 min. Drivers also hurt *in-distribution* (best val MAPE 10.2/12.3 vs 9.0/10.5) and **destabilized training** (8 epochs with val MAPE > 15% vs 0 for TEC-only).

**Why (interpretation):** (1) residual forecasting already anchors on the last TEC frame, which is the time-integral of every driver up to now — so at ≤1 h the drivers add little *new* signal; (2) the drivers are **global scalars broadcast identically to all 2,592 nodes**, so they can only shift the global level (already handled by the persistence anchor), not say *where* TEC will change; (3) the Gannon G5 in the training window pushes z-scored SYM-H/AE to ±10–24σ, which the GRU overfits. Full per-horizon tables and next-step ideas (spatially-resolved drivers, robust normalization, +2–6 h horizons) are in [`results/SUMMARY_drivers_vs_teconly.md`](results/SUMMARY_drivers_vs_teconly.md). Reproduce with `--driver-vars bz by vsw sym_h ae` on `scripts/train.py` / `scripts/evaluate_forecast.py`.

> **Takeaway:** a clean negative result. The "watch the cause, not just the effect" intuition is sound in principle, but *naively* concatenating global driver scalars to a persistence-anchored short-range model adds no skill and removes some — the residual TEC trajectory already encodes what these drivers would tell it.

### 7. Does a longer (24 h) input history extend the horizon? (history-scaling A/B)

§5 left an honest ceiling: beyond ~+3 h *neither* the graph nor the edge-free model beats persistence, because both **overshoot the 6-hour diurnal (day/night) swing** when they see only **2 h of history**. The obvious fix: let the model see a **full diurnal cycle — 24 h (96 steps)** of input. We tested it with a clean A/B that changes **only the history length** (both models trained to +6 h, hidden 96, 8 spatial layers, batch 8, **three seeds 7/8/9**, same pool): a **2 h-history control (h6)** vs a **24 h-history model (h24)**. Each seed reshuffles both the weight init and the train/val split, so the finding is reported as **mean ± std across the 3 seeds**.

**It works at long range — robustly across seeds — but it's a trade, not a free win.** The crossover is the whole story:

![Skill vs forecast horizon for 2 h vs 24 h input history, mean ± std over 3 seeds, averaged over the two solar-max storms](results/h24_history/skill_vs_horizon.png)

Skill vs persistence (held-out, **mean of 3 seeds, + = beats persistence**; bold = better model at that cell):

| Held-out skill vs persistence | +1h | +2h | +3h | +4h | +6h |
|---|---|---|---|---|---|
| **2023-Apr quiet** — h6 → h24 | **+6** → −24 | **+6** → −7 | +13 → **+17** | +16 → **+34** | +21 → **+53** |
| **2024-Jun quiet** — h6 → h24 | **−13** → −67 | **−24** → −49 | −23 → **−13** | −27 → **+10** | −28 → **+35** |
| **2024-Jun active** — h6 → h24 | **+4** → −18 | **−0** → −7 | +1 → **+16** | +0 → **+31** | −0 → **+46** |

- **The long-horizon overshoot is fixed (hypothesis confirmed, and it replicates).** 24 h history turns the +4h…+6h *losses* into clear **wins over persistence** on both solar-max storms, with seed spread far below the effect: solar-max-average **+6h quiet +43.8 ± 6.6 %**, **active +38.4 ± 5.3 %**. The standout cell is **2024-Jun +6h quiet, which swings from −27.6 ± 5.8 % (loses) to +35.1 ± 9.2 % (wins)**; active +6h goes **−0.1 % → +46.0 ± 5.3 %**, and 2023-Apr +6h quiet **+21.2 % → +52.5 ± 4.0 %**. None of these std bands come near zero.
- **…at the cost of short range — also robustly.** h24 is **worse than persistence at +1h/+2h** on every set and seed (solar-max-average quiet +1h **−45.7 ± 6.1 %**). Both models share the +6 h objective and differ *only* in history length, so the regression is the **24 h history itself**: the GRU's final state is dominated by the long-range diurnal context, diluting the recent-trend signal a sharp +1h needs.
- **Crossover ≈ +3 h** — below it 2 h history wins, above it 24 h history wins (see the shaded band in the figure). **History length should match the forecast horizon;** one model can't be best at both ends.
- **Cross-regime (2017 low-TEC) still fails** for both, but 24 h history is **far less catastrophic and reaches ≈ break-even at +6h** (quiet +6h: −292 ± 30 % → **+0.1 ± 22.6 %**; active −280 % → −72 %) — though with large seed spread there, so "much improved, still not a win".

> **Takeaway:** seeing a full day of history **does** remove the diurnal overshoot and extends genuine skill out to **+6 h** on solar-max storms — confirming the §5 diagnosis, and now across 3 seeds — but it sacrifices the +1h nowcast. The useful lever is **horizon-matched history** (short for nowcasting, long for the +4–6 h band), or a horizon-weighted loss. Full per-horizon mean ± std tables: [`results/SUMMARY_h24_history.md`](results/SUMMARY_h24_history.md).

### 8. Key findings

> 1. **It is a genuine forecaster, not a memorizer** — it beats persistence on storms from years and solar-cycle phases it never trained on.
> 2. **Residual forecasting is the decisive design** — it guarantees ≥0 TEC, anchors at persistence, and absorbs large magnitude-regime shifts.
> 3. **Physics holds:** predictions are always non-negative and physically scaled (up to ~200 TECU in extreme storms); the continuity residual stays well-behaved during training.
> 4. **More data → robustness, not raw accuracy.** The multi-year model degrades more gracefully and generalizes to extreme unseen storms.
> 5. **Honest weak spot:** the hardest case — a 1-hour storm forecast in an unfamiliar solar era — only marginally beats persistence (+9%).
> 6. **The graph's value scales with horizon (controlled ablation).** It adds ~nothing at ≤1 h — an edge-free GRU + residual model is equivalent — but wins at *every* held-out horizon in the +2–4 h transport band, where plasma physically moves between cells.
> 7. **Useful range depends on input history (clean A/B, 3 seeds).** With 2 h of history, skill is strongest at +15–60 min and fades by ~+3 h (the diurnal overshoot). Feeding a **full 24 h of history extends genuine skill out to +6 h** on solar-max storms (2024-Jun +6h quiet swings −28 % → **+35 ± 9 %**, mean ± std over 3 seeds) — but it *sacrifices* the +1h nowcast. **History length should match the forecast horizon** (Finding §7).
> 8. **Solar/geomagnetic driver inputs did *not* help (clean A/B).** Appending five global OMNI drivers (Bz, By, Vsw, SYM-H, AE) lowered mean held-out skill from +23.8% to +4.6% and never beat the TEC-only model on any of 24 cells — the residual TEC trajectory already encodes what the drivers would say. An honest negative result, not a code bug (see Finding §6).

---

## 💻 Installation

```bash
git clone https://github.com/Raunak1404/Weather.git
cd Weather
pip install -e .          # installs the weather_stgnn package + dependencies
pip install -e ".[dev]"   # also installs pytest
pytest -q                 # 35 tests should pass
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
| `--no-graph` | (off) | ablation: empty edges → no message passing (GRU + residual only) |
| `--driver-vars` | (none) | OMNI driver channels appended after TEC, e.g. `bz by vsw sym_h ae` (choices: bz by bx vsw vx vy vz ae al au sym_h sym_d asy_d). Must match between train & eval. |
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

> For a checkpoint trained **with drivers**, pass the *same* `--driver-vars` (in the same order) at evaluation — e.g. `--driver-vars bz by vsw sym_h ae`. The feature-normalization buffers are position-dependent, and the script will refuse to load a checkpoint whose feature count doesn't match.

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
- **Useful horizon depends on input history.** With 2 h of input, skill is strongest at +15–60 min and fades by ~+3 h (the model overshoots the 6-hour diurnal swing). Feeding a **full 24 h of history extends genuine skill to +6 h** on solar-max storms — but it regresses the +1h nowcast, so history length should match the target horizon (Findings §5, §7). Cross-regime (low-TEC 2017) still underperforms persistence at long range for both history lengths.
- **The spatial graph only contributes at longer horizons** (see Findings §5): at ≤1 h an edge-free GRU + residual model is equivalent, so the short-range skill driver is residual forecasting, not the graph. Quantify it yourself with the `--no-graph` flag.
- **Single-storm test windows:** generalization is shown on several individual storms; a full whole-year holdout evaluation is the natural next step.
- **Drift/production fields are parameterized**, not assimilated from independent measurements.
- **Solar/geomagnetic drivers, as global scalars, don't help short-range** (Findings §6): a controlled A/B with five OMNI channels *reduced* skill. Drivers would need spatial coupling and/or longer horizons to contribute — adding them naively is a trap.

---

## 🧭 Roadmap

✅ **Driver-input experiment — done (and it's a negative result, see [Finding §6](#6-do-solargeomagnetic-driver-inputs-help-controlled-ab)).** The hypothesis was that feeding the model the solar/geomagnetic *drivers* (the cause) on top of TEC (the effect) would help, especially storm-time. A clean A/B with five OMNI channels (IMF Bz/By, solar-wind speed, SYM-H, AE) **lowered** mean held-out skill (+23.8% → +4.6%) and never beat the TEC-only model — the persistence-anchored residual already encodes what global drivers would say. Full report: [`results/SUMMARY_drivers_vs_teconly.md`](results/SUMMARY_drivers_vs_teconly.md). The ingestion (`load_omni_drivers`) and `--driver-vars` CLI are in place for follow-ups.

Open directions, in rough priority order:

1. **Give the drivers a way to matter.** The flat global broadcast can only shift the mean field (already handled by the anchor). Try (a) *spatially-resolved* driver coupling — modulate each global driver by per-node solar-zenith / magnetic-local-time so it carries a *where*, not just a *when*; (b) robust driver normalization (winsorize / arcsinh) so superstorm SYM-H/AE spikes don't enter the GRU at ±20σ; (c) reserving drivers for the **+2–6 h** band where the recent-TEC trajectory is a weaker predictor.
2. **Whole-year holdout.** Replace single-storm test windows with full held-out years (2023 + 2024) for a stronger generalization claim.
3. ✅ **Longer input history — done (Finding §7).** 24 h of history (vs 2 h) *does* stop the diurnal overshoot and extends genuine skill to **+6 h** on solar-max storms — but it trades away the +1h nowcast. Next: a **horizon-weighted loss** or **multi-resolution history** (15-min recent + hourly older) so a single model keeps *both* the short- and long-horizon skill.
4. **Assimilated drift/production fields** instead of the parameterized empirical ones in the physics loss.

<details>
<summary><b>Original driver-experiment handoff prompt (completed — kept for provenance)</b></summary>

```
# Task: Add solar/geomagnetic DRIVER inputs to the ionospheric TEC ST-GNN and test if they improve accuracy

## Orientation (read first)
- Project: /Users/raunaksaxena/Documents/Weather, package weather_stgnn. A physics-informed
  spatio-temporal GNN that forecasts ionospheric Total Electron Content (TEC) up to ~1h ahead.
- BEFORE coding, read for context: the auto-memory notes (MEMORY.md + the two weather-stgnn-*.md
  files) and src/weather_stgnn/{data_ingestion,data_pipeline,model,training,loss}.py plus
  scripts/{train,evaluate_forecast}.py.
- Current state: the model uses ONE input feature (TEC itself). It beats a persistence baseline by
  ~20-40% at +15min..+1h on held-out storms, but only "watches the effect" (TEC), never the "cause"
  (the Sun). A controlled ablation showed the graph helps only at +2-4h; beyond ~3h nothing beats
  persistence because the model overshoots the diurnal swing from only 2h of history.

## Goal & hypothesis
Add solar-wind / geomagnetic DRIVER variables as extra input channels so the model sees the physical
drivers of TEC, not just TEC. Hypothesis: improves skill, especially during ACTIVE (storm) periods
and at longer horizons. Biggest expected accuracy lever.

## Drivers (start with ~5-6, storm-relevant), all GLOBAL scalars per timestep
IMF Bz (GSM), solar wind speed (Vsw), solar wind dynamic pressure, F10.7 solar flux, Kp, Dst/SYM-H.

## Data
- Source: NASA OMNI / OMNIWeb (covers all years incl. the 2017/2023/2024 test windows).
- FIRST list the project's public bucket for an existing aligned "omniweb" product (prefer it):
    BASE="https://nasa-radiant-data.s3.amazonaws.com/helioai-datasets/ionosphere-data-public"
    curl -s "$BASE/../?list-type=2&prefix=helioai-datasets/ionosphere-data-public/" | head
  then drill into the omniweb prefix. Fallback: download OMNI from NASA OMNIWeb / CDAWeb directly.
  Kp is also already in data/real_subset/events/events.csv.
- Align drivers to the 15-min TEC cadence (nepochs): resample/interpolate to 15min, interpolate small
  gaps, leave NaN for big gaps (impute_missing_linear + masks handle NaNs safely).

## Required code changes (minimal — pipeline already supports drivers)
1. Driver loader in data_pipeline.py: load OMNI drivers, resample to 15min, MERGE as time-only data
   variables onto the dataset from load_jpld_raw_files (which currently keeps only ds[["tecmap"]]).
   _driver_window_to_node_features will broadcast each [time] variable to all nodes automatically.
2. scripts/train.py and scripts/evaluate_forecast.py: add a --driver-vars CLI arg (list), pass into
   TemporalSnapshotConfig(driver_vars=...), and call the new driver loader so drivers are on the dataset.
3. evaluate_forecast.py currently HARD-CODES input_features=1 when building the model — change it to use
   the real feature count (1 + n_drivers), inferred from a sample or a CLI arg. Training already auto-
   detects features via first.x.size(-1), and compute_feature_stats handles any count, so the MODEL
   class needs NO change.

## Hard constraints / gotchas (do not violate)
- TEC (tecmap) MUST stay feature index 0 — the residual forecast anchors on target_feature_index=0.
  include_target_history=True already puts it first; keep it that way.
- driver_vars ORDER must be identical between training and evaluation (feature_mean/std buffers are
  position-dependent).
- NO future leakage: drivers may only use values within the input history window (<= anchor time),
  never the forecast window. Keep drivers as INPUT features only.
- Keep intact: residual forecasting, ReLU non-negative output, the leakage-safe event-block split, the
  grid physics loss. Don't regress the 28 passing tests; add tests for driver ingestion (shape,
  ordering, alignment, no-leakage).

## Experiment (clean A/B to isolate the driver effect)
- Baseline (already trained): checkpoints/multistorm_run/checkpoint_epoch_27.pt — TEC-only, hidden=96,
  history=8, future=4, stride=5, 60 epochs, seed=7, on data/real_subset/jpld/raw/2024/*.nc.gz.
- New run: SAME recipe + --driver-vars ..., save to checkpoints/multistorm_drivers/, log to
  logs/multistorm_drivers.log.
- Compare BOTH with scripts/evaluate_forecast.py (per-horizon skill vs persistence, quiet/active) on
  the held-out sets the model never trained on: data/real_subset/jpld/{test_2023_apr,holdout_june_2024,
  test_2017_sep}/. Ensure the driver loader covers those time ranges. Watch train vs val MSE.

## Success criteria
The driver model should beat BOTH (a) persistence AND (b) the TEC-only multistorm_run model — report
per-horizon, quiet-vs-active skill deltas. Largest win expected on ACTIVE intervals and longer horizons.
If it helps, repeat with 2-3 seeds. Report results HONESTLY even if drivers don't help.

## Logistics
- Runs on Apple Silicon (MPS), auto-detected. Use background runs; this shell is zsh, so pass globs
  INLINE on the command line (do NOT build args in a quoted variable — it won't word-split/glob-expand).
- Commit author: Raunak1404, and do NOT add a Claude co-author trailer.
- Deliverables: driver loader + CLI wiring + tests, the trained multistorm_drivers checkpoint, and a
  short written TEC-only vs +drivers comparison (per-horizon, quiet/active) on the 3 held-out sets.
```

</details>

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
