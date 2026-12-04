# Shallow diffusion step sweep

- experiment: `opencpop_structmel_cpu`, checkpoint: `2000`, utterances: 10
- depth = 1 - T_start_infer, sampling steps = Euler steps

## aux_decoder

| depth | steps | mel L1 | mel L2 | harmonicity (dB) | harmonic survival | seam step |
|---|---|---|---|---|---|---|
| 0.10 | 8 | 0.885 | 1.167 | 0.50 | -0.001 | 0.435 |
| 0.20 | 8 | 0.902 | 1.188 | 0.50 | 0.003 | 0.447 |
| 0.30 | 8 | 0.920 | 1.210 | 0.51 | 0.007 | 0.454 |
| 0.40 | 8 | 0.930 | 1.224 | 0.51 | 0.010 | 0.459 |
| 0.50 | 8 | 0.947 | 1.246 | 0.52 | 0.014 | 0.462 |

## structured

| depth | steps | mel L1 | mel L2 | harmonicity (dB) | harmonic survival | seam step |
|---|---|---|---|---|---|---|
| 0.10 | 8 | 1.399 | 1.800 | 1.07 | -0.034 | 1.140 |
| 0.20 | 8 | 1.309 | 1.684 | 1.09 | -0.009 | 1.021 |
| 0.30 | 8 | 1.220 | 1.570 | 1.12 | 0.026 | 0.914 |
| 0.40 | 8 | 1.130 | 1.456 | 1.13 | 0.035 | 0.813 |
| 0.50 | 8 | 1.057 | 1.365 | 1.11 | 0.012 | 0.722 |

## Recommendation

- best initial mel source: **aux_decoder**
- depth (knee): 0.10 -> `T_start_infer = 0.900`, `K_step_infer = 100`
- sampling steps: 8

See `recommended_overlay.yaml` and `report.json`.
