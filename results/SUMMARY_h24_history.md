# Does a 24-hour input history fix the long-horizon overshoot? (h6 vs h24)

**Question.** The +6h model with only **2 h of input history (8 steps)** beats persistence at
≤+3h but *overshoots the 6-hour day/night (diurnal) swing* beyond ~+3h, losing to persistence. Does
extending the input history to a **full diurnal cycle, 24 h (96 steps)**, remove that overshoot and
extend real skill further out?

**Verdict (short).** **Partially — and it's a trade, not a free win.** 24 h of history *does* fix
the long-horizon overshoot: it turns the +4h…+6h losses into clear **wins over persistence** on both
solar-max storms (the core hypothesis is confirmed). But it **regresses short range** (+1h/+2h go
negative), so it fails the "don't regress +1h" criterion. The optimal history length **scales with the
forecast horizon**: 2 h is best for nowcasting (+1h), 24 h is best for the +4h…+6h band.

---

## Setup (clean, matched A/B isolating history length)

| | h6 (control) | h24 (treatment) |
|---|---|---|
| Input history | **2 h** (8 steps) | **24 h** (96 steps) |
| Forecast | +6 h (24 steps) | +6 h (24 steps) |
| hidden / spatial-layers | 96 / 8 | 96 / 8 |
| batch / lr / epochs / seed | 8 / 1e-3 / 45 / 7 | 8 / 1e-3 / 45 / 7 |
| λ-physics (warmup5/ramp10) | 0.05 | 0.05 |
| checkpoint | `checkpoints/h6_graph_b8/checkpoint_epoch_45.pt` | `checkpoints/h24_graph_b8/checkpoint_epoch_45.pt` |

Both models share the **identical recipe except input-history length**, so any difference is the
history. Trained on the same 2024 Jan–May pool; evaluated on three held-out storms the model never
trained on. Raw per-horizon outputs: `results/h24_history/eval*.txt`.

**Why batch 8, not the original h6 batch 16?** The 96-step GRU's cuDNN training reserve is ~25.8 GB at
batch 16 (16 graphs × 2 592 nodes × 96 steps in one workspace allocation) — it OOMs even a 24 GB L4 (and
thrashed the 16 GB Mac into swap). batch 8 fits (~21 GB). To keep the A/B clean we **retrained the h6
control at the same batch 8** rather than comparing against the pre-existing batch-16 h6 (batch 8 actually
*helped* h6, so the old comparison would have overstated h24's gain). Run on a GCP L4 GPU (~14 s/epoch).

---

## Results — skill vs persistence (% improvement; **+ = beats persistence**)

### 2023-Apr G4 (solar max, unseen year)
| Horizon | h6 quiet | **h24 quiet** | h6 active | **h24 active** |
|---|---|---|---|---|
| +1h | **+14.2** | −24.9 | **+6.5** | −60.4 |
| +2h | **+5.5** | −14.2 | −3.6 | −45.0 |
| +3h | +14.5 | +13.7 | **+6.7** | −11.0 |
| +4h | +18.0 | **+30.5** | +7.5 | **+7.7** |
| +6h | +21.9 | **+48.1** | +4.9 | **+24.7** |

### 2024-Jun G3 (unseen storm, same year)
| Horizon | h6 quiet | **h24 quiet** | h6 active | **h24 active** |
|---|---|---|---|---|
| +1h | **+0.2** | −79.5 | **+10.1** | −23.0 |
| +2h | **−25.2** | −68.9 | **−0.6** | −16.8 |
| +3h | −16.7 | −24.3 | +2.8 | **+10.7** |
| +4h | −20.4 | **−0.8** | +2.6 | **+25.8** |
| +6h | −24.0 | **+24.7** | +1.1 | **+40.1** |

### 2017-Sep G4 (declining phase, low-TEC cross-regime)
| Horizon | h6 quiet | **h24 quiet** | h6 active | **h24 active** |
|---|---|---|---|---|
| +1h | **−23.1** | −55.8 | **−23.7** | −231.9 |
| +2h | −95.7 | **−81.4** | −107.6 | −269.0 |
| +3h | −160.0 | **−38.9** | −150.8 | **−194.1** |
| +4h | −220.4 | **−29.6** | −206.6 | **−164.8** |
| +6h | −291.5 | **−25.7** | −267.3 | **−122.1** |

(**bold** = the better model at that cell.) All runs: **0 negative predictions** (0 / 58–64 M);
prediction ranges physical (0–167 TECU on 2023, 0–103 on 2024, 0–86 on 2017).

---

## Interpretation

1. **The hypothesis is confirmed at long range.** On both solar-max storms, 24 h history **removes the
   diurnal overshoot** and beats persistence at +4h…+6h, exactly the band where 2 h history failed. The
   single most telling cell: **2024-Jun quiet +6h swings from h6 −24% to h24 +25%** (a loss becomes a
   win); active +6h goes **+1% → +40%**. On 2023-Apr quiet +6h, **+22% → +48%**.

2. **But it costs short range.** h24 is **worse than persistence at +1h/+2h** on every set, and worse
   than the 2 h-history control. Because both models share the +6h objective and differ *only* in
   history length, this regression is caused by the **24 h history itself**: the GRU's final hidden
   state is now dominated by the long-range diurnal context, diluting the recent-trend signal that makes
   a sharp +1h delta. So the **"don't regress +1h" success criterion fails.**

3. **Crossover ≈ +3h…+4h.** Below it, 2 h history wins; above it, 24 h history wins. **History length
   should match the forecast horizon** — a single model can't be best at both ends.

4. **Cross-regime (2017) still fails — but less catastrophically.** On the low-TEC 2017 era (trained
   only on high-TEC 2024), *neither* model beats persistence, but 24 h history is **far less
   catastrophic at long range** (quiet +6h: h6 **−292%** vs h24 **−26%**; active +6h: −267% vs −122%).
   The 2024→2017 magnitude regime shift dominates here (consistent with prior driver/regime findings);
   diurnal awareness stabilises the long-horizon trajectory but doesn't rescue the magnitude shift.

5. **Physics intact** throughout (non-negative, physically-scaled TEC).

### +1h sanity check
Answered via the **matched h6@b8 control** (cleaner than the cross-config `multistorm_run`, which differs
in batch size and was trained for +1h). h24's +1h skill is **negative** (−24.9% to −79.5% quiet) vs
h6@b8's +0.2…+14.2% and vs the production short-range `multistorm_run` (+22–31% documented). **24 h
history clearly hurts +1h.** Confirmed.

## Caveats
- **batch 8, single seed.** The A/B is internally matched (both batch 8), but VRAM forced batch 8 < the
  original batch 16, and this is one seed. The long-horizon direction is large and consistent across
  both solar-max sets, so it is not noise; 2–3 seeds would make it bulletproof.
- **Validation sets differ slightly by history length** (96-step windows start 88 steps later than
  8-step windows), so compare **skill-vs-persistence within each set**, not raw MAPE across models.
- **One model, one objective.** A horizon-weighted loss or a dedicated short-range head could plausibly
  recover +1h while keeping the +6h gain — the natural next experiment.
