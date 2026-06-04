# Driver-input A/B: TEC-only vs +OMNI-drivers

**Question:** does feeding the model solar-wind / geomagnetic *drivers* (the cause of TEC) as extra input channels improve short-range TEC forecast skill, especially during storms and at longer horizons?

**Setup (clean A/B, identical recipe).** Both models: hidden=96, history=8 (2 h), future=4 (+15..+60 min), spatial-stride 5, GraphConv×4, residual forecast, λ_phys=0.05, lr=1e-3, 60 epochs, seed=7, trained on the same 2024 Jan–May pool (train=400 / val=292 samples — *identical* split; the TEC feature stats are byte-identical: mean=31.274 std=24.265). The only difference is `--driver-vars bz by vsw sym_h ae` (IMF Bz/By [GSE], solar-wind speed, SYM-H = high-cadence Dst, AE), giving 6 input features instead of 1. Drivers come from the project's pre-aligned 15-min OMNIWeb product (zero NaN across all four windows) and are appended *after* TEC, so TEC stays feature 0 for the residual anchor.

**Epoch selection.** Baseline picked by best validation MAPE → epoch 27 (val 8.99 quiet / 10.49 active). Applying the *same rule* to the drivers run gives epoch 7 (val 10.18 / 12.32 — already worse, and an early epoch). For robustness we also evaluate the most-converged drivers epoch by val-MSE, epoch 36 (val 10.51 / 12.23).

## In-distribution validation (same 292-sample val set)

| model | best val quiet MAPE | best val active MAPE | epochs with val MAPE>15% | training |
|---|---|---|---|---|
| TEC-only (ep27) | **8.99** | **10.49** | 0 / 60 | smooth |
| +drivers (ep7) | 10.18 | 12.32 | 8 / 60 | unstable (val MAPE swings to 20.9%) |

Drivers **hurt** even in-distribution: best val MAPE is ~1.2–1.8 pts worse, the best epochs are very *early* (3–18) and training is unstable. Driver epoch 36 reaches a *lower train MSE* (5.79 vs 5.98) but a *higher* val MAPE — i.e. it overfits the storm-heavy training window. (Mechanism: the Gannon G5 in the train pool drives SYM-H to −514 nT ≈ −24σ after z-scoring, so storm-time drivers enter the GRU as extreme outliers.)

## Held-out skill vs persistence (% improvement; higher = better)

### 2023-Apr G4 (unseen year, solar-max) — quiet n=565, active n=480
| bucket | horizon | TEC-only ep27 | +drivers ep7 | +drivers ep36 |
|---|---|---|---|---|
| quiet | +15min | **+29.2** | +9.0 | +19.1 |
| quiet | +30min | **+29.7** | +13.6 | +24.2 |
| quiet | +45min | **+28.2** | +17.7 | +25.0 |
| quiet | +60min | **+25.0** | +14.6 | +25.2 |
| active | +15min | **+23.1** | -3.0 | +2.9 |
| active | +30min | **+26.5** | +5.0 | +13.6 |
| active | +45min | **+25.5** | +9.0 | +16.5 |
| active | +60min | **+20.5** | +6.8 | +16.8 |

### 2024-Jun G3 (unseen storm, same year) — quiet n=565, active n=480
| bucket | horizon | TEC-only ep27 | +drivers ep7 | +drivers ep36 |
|---|---|---|---|---|
| quiet | +15min | **+22.0** | +2.2 | -10.6 |
| quiet | +30min | **+23.4** | +2.3 | -5.9 |
| quiet | +45min | **+21.2** | -1.1 | -12.6 |
| quiet | +60min | **+14.7** | -8.7 | -15.9 |
| active | +15min | **+28.4** | +9.2 | +6.6 |
| active | +30min | **+26.2** | +10.2 | +9.1 |
| active | +45min | **+24.4** | +9.6 | +6.2 |
| active | +60min | **+21.0** | +6.7 | +5.3 |

### 2017-Sep G4 (different solar phase, lower TEC) — quiet n=233, active n=812
| bucket | horizon | TEC-only ep27 | +drivers ep7 | +drivers ep36 |
|---|---|---|---|---|
| quiet | +15min | **+30.7** | +5.3 | +20.6 |
| quiet | +30min | **+27.2** | -0.8 | +19.8 |
| quiet | +45min | **+25.2** | -5.8 | +18.1 |
| quiet | +60min | **+18.0** | -13.5 | +14.1 |
| active | +15min | **+26.3** | -23.1 | -42.9 |
| active | +30min | **+24.7** | -17.1 | -21.0 |
| active | +45min | **+21.0** | -22.6 | -13.7 |
| active | +60min | **+8.8** | -25.6 | -9.0 |

## Verdict

- **Mean held-out skill (24 cells): TEC-only +23.8%  vs  +drivers +4.6% (ep36) / -0.0% (ep7).**
- Taking the *best* of the two driver epochs per cell (generous to drivers): drivers **beat** TEC-only in **0/24** cells, tie in **1**, **lose** in **23**, and fall **below persistence in 6** cells (the TEC-only model never loses to persistence on these sets).
- The damage is **largest on ACTIVE/storm intervals and at short horizons** — the exact regime the hypothesis predicted a *gain*. 2017-Sep active (the most storm-heavy set, n=812) collapses to −43% at +15 min.
- The one near-tie is 2023-Apr quiet +60 min (+25.2 vs +25.0).

**Conclusion: adding these OMNI drivers as naive, globally-broadcast extra input channels does NOT improve TEC forecast accuracy — it degrades it across the board and destabilizes training. The TEC-only residual ST-GNN remains the best model.** Honest negative result.

### Why drivers don't help here (interpretation)

1. **Residual anchoring already captures the drivers' integrated effect.** The model predicts `last_TEC + Δ`; the most recent TEC frame is itself the time-integral of every driver up to now, so at ≤1 h the drivers carry little *new* information beyond the recent TEC trajectory.
2. **Global scalars add no spatial information.** Each driver is broadcast identically to all 2,592 nodes, so it can only shift the global level (which the persistence anchor already handles) — it cannot tell the model *where* TEC will change.
3. **Extreme storm values destabilize optimization.** Including the Gannon G5 in training makes z-scored SYM-H/AE inputs reach ±10–24σ, which the GRU overfits, hurting normal-time and unseen-storm predictions alike.

### What would be worth trying next (not done here)
- Drivers as a *spatially-resolved* signal (e.g. per-node solar-zenith / magnetic-local-time modulation of the global driver), not a flat broadcast.
- Robust/clipped driver normalization (e.g. per-driver winsorize or arcsinh) so superstorm spikes don't dominate.
- Reserving drivers for **longer horizons** (+2–6 h) where the recent-TEC trajectory is a weaker predictor and the graph already earns its place.
