### Main result (3 seeds, LR 2e-3)

| Model | Added params | Val PPL (mean ± std) | Test PPL (mean ± std) | Δ val PPL vs baseline |
|---|---|---|---|---|
| Baseline | +0 | 44.64 ± 0.41 | 40.69 ± 0.32 |  |
| G1 SDPA gate (elementwise) | +393,216 | 42.23 ± 0.07 | 38.42 ± 0.17 | -5.4% |
| G1 SDPA gate (headwise) | +12,288 | 42.13 ± 0.28 | 38.38 ± 0.27 | -5.6% |

### Ablations (seed 0, LR 2e-3)

| Variant | Paper row | Added params | Val PPL | Test PPL | Δ val vs baseline s0 | Paper Δ PPL (15B MoE) |
|---|---|---|---|---|---|---|
| G1 SDPA gate (headwise) | 10 | +12,288 | 42.02 | 38.38 | -4.8% | −3.9% |
| G1 SDPA gate (elementwise) | 5 | +393,216 | 42.13 | 38.65 | -4.5% | −4.4% |
| G1 head-shared gate | 12 | +49,152 | 42.52 | 38.85 | -3.7% | −3.7% |
| G2 value gate (headwise) | 11 | +12,288 | 42.72 | 39.14 | -3.2% | −3.6% |
| G2 value gate | 6 | +393,216 | 42.87 | 39.15 | -2.8% | −3.4% |
| G1 SiLU gate (mult.) | 15 | +393,216 | 43.27 | 39.63 | -1.9% | −3.4% |
| G5 dense-output gate | 9 | +393,216 | 43.43 | 39.74 | -1.6% | −0.1% |
| G3 key gate | 7 | +393,216 | 43.91 | 40.32 | -0.5% | −0.2% |
| G4 query gate | 8 | +393,216 | 44.04 | 40.07 | -0.2% | −0.7% |
| Baseline | 1 | +0 | 44.13 | 40.36 |  | – |
| G1 SiLU gate (additive) | 14 | +393,216 | 44.68 | 40.80 | +1.2% | −3.4% |
| Baseline, param-matched (wider FFN) | 2–4* | +391,680 | 44.77 | 40.73 | +1.5% | −0.8% to −1.2% |
| RMSNorm after SDPA (no gate) | T3 | +192 | 52.17 | 47.64 | +18.2% | −3.0% |

### Learning-rate sweep (seed 0)

| Peak LR | Baseline val PPL | G1 val PPL | Δ | Baseline max act. | G1 max act. | Diverged? |
|---|---|---|---|---|---|---|
| 0.002 | 44.13 | 42.13 | -4.5% | 22 | 11 | no |
| 0.006 | 46.77 | 43.60 | -6.8% | 543 | 292 | no |
| 0.012 | 49.35 | 48.69 | -1.3% | 1752 | 745 | no |
| 0.024 | 55.61 | 52.81 | -5.0% | 5086 | 3854 | no |

### Attention sink and activations

| Setting | Model | First-token attention (avg over heads & layers) | Most sink-like head | Max \|hidden\| | Mean gate score | Val PPL |
|---|---|---|---|---|---|---|
| Random windows, QK-norm (main runs, seed 0) | Baseline | 1.2% | 2.0% | 22.0 | – | 44.13 |
| Random windows, QK-norm (main runs, seed 0) | G1 gate | 1.3% | 1.9% | 11.0 | 0.35 | 42.13 |
| BOS token, QK-norm | Baseline | 3.6% | 11.3% | 41.2 | – | 44.95 |
| BOS token, QK-norm | G1 gate | 2.6% | 4.7% | 23.9 | 0.37 | 42.40 |
| BOS token, no QK-norm | Baseline | 4.6% | 21.4% | 52.4 | – | 45.84 |
| BOS token, no QK-norm | G1 gate | 2.7% | 4.6% | 16.9 | 0.36 | 43.74 |

G1 elementwise (seed 0): 21% of gate scores are below 0.1.

### Length extrapolation (trained at 256, RoPE without scaling; mean of 3 seeds, first 64k val tokens)

| Model | PPL @256 | PPL @512 | PPL @1024 | Rise 256→1024 |
|---|---|---|---|---|
| Baseline | 40.55 | 42.36 | 47.16 | +16.3% |
| G1 SDPA gate (elementwise) | 38.18 | 39.44 | 43.12 | +12.9% |
| G1 SDPA gate (headwise) | 37.89 | 39.24 | 43.20 | +14.0% |

### Light (laptop) config, seed 0

| Model | Val PPL | Test PPL |
|---|---|---|
| Baseline | 96.75 | 87.24 |
| G1 SDPA gate (elementwise) | 85.57 | 77.38 |
| G1 SDPA gate (headwise) | 86.96 | 78.29 |
