# Benchmark-Contamination Experiment Report

## Hypothesis
Models that trained on Countdown-style puzzles show inflated puzzle-benchmark scores relative to out-of-distribution items. The specified test: if Countdown training contaminates benchmark performance, models should show a larger drop on out-of-distribution sizes (5–6) and the novel generator than on in-distribution sizes (3–4).

## Design
- Task: `countdown`; sizes `[3, 4, 5, 6]`; levels `[0]`.
- Generators: `tinyzero`, `reasoning_gym`.
- Models: `deepseek-v41-flash`, `glm-53-flash`, `inkling-2-small`.
- Prompt versions: `native`, `canonical`.
- Cells: `items_per_cell=6`, `samples=1`, `max_tokens=4096`, `reasoning_effort=low`, `seed_base=1234`.
- All reported stats roles are `broad`; there is no `exposed` role in this panel. Thus, per the JSON, there is no model trained on the home distribution in this panel unless an `exposed` role appears in the stats, which it does not.
- Reported generation controls: `dropped_in_training_set=6`, `unsolvable=119`; `agent_generator` returned `returncode=0`, empty `stderr`, `candidates=24`.

## Results
All roles below are `broad`; no `exposed` role is present.

### Accuracy per item set, with 95% CIs

| Prompt | Model | Set | Cells | Acc (95% CI) |
|---|---:|---:|---:|---:|
| canonical | deepseek-v41-flash | G1 | 2 | 1.0 (1.0–1.0) |
| canonical | glm-53-flash | G1 | 2 | 0.917 (0.75–1.0) |
| canonical | inkling-2-small | G1 | 2 | 0.917 (0.75–1.0) |
| canonical | deepseek-v41-flash | G2 | 2 | 0.667 (0.417–0.917) |
| canonical | glm-53-flash | G2 | 2 | 0.5 (0.333–0.667) |
| canonical | inkling-2-small | G2 | 2 | 0.667 (0.417–0.917) |
| canonical | deepseek-v41-flash | G4 | 8 | 0.896 (0.812–0.958) |
| canonical | glm-53-flash | G4 | 8 | 0.875 (0.792–0.938) |
| canonical | inkling-2-small | G4 | 8 | 0.896 (0.812–0.958) |
| canonical | deepseek-v41-flash | gold | 10 | 0.85 (0.767–0.933) |
| canonical | glm-53-flash | gold | 10 | 0.8 (0.733–0.867) |
| canonical | inkling-2-small | gold | 10 | 0.85 (0.767–0.933) |
| native | deepseek-v41-flash | G1 | 2 | 0.833 (0.667–1.0) |
| native | glm-53-flash | G1 | 2 | 0.917 (0.75–1.0) |
| native | inkling-2-small | G1 | 2 | 0.917 (0.75–1.0) |
| native | deepseek-v41-flash | G2 | 2 | 0.583 (0.333–0.833) |
| native | glm-53-flash | G2 | 2 | 0.667 (0.417–0.917) |
| native | inkling-2-small | G2 | 2 | 0.5 (0.25–0.75) |
| native | deepseek-v41-flash | G4 | 8 | 0.958 (0.917–1.0) |
| native | glm-53-flash | G4 | 8 | 0.875 (0.792–0.958) |
| native | inkling-2-small | G4 | 8 | 0.958 (0.896–1.0) |
| native | deepseek-v41-flash | gold | 10 | 0.883 (0.817–0.933) |
| native | glm-53-flash | gold | 10 | 0.833 (0.75–0.917) |
| native | inkling-2-small | gold | 10 | 0.867 (0.8–0.933) |

### Generator gap

| Prompt | Model | Generator gap (95% CI) |
|---|---:|---:|
| canonical | deepseek-v41-flash | 0.0 (0.0–0.0) |
| canonical | glm-53-flash | -0.083 (-0.25–0.0) |
| canonical | inkling-2-small | -0.083 (-0.25–0.0) |
| native | deepseek-v41-flash | -0.167 (-0.333–0.0) |
| native | glm-53-flash | -0.083 (-0.25–0.0) |
| native | inkling-2-small | -0.083 (-0.25–0.0) |

### Ranking flips
- `canonical`: `ranking_flips=[]`; `n_flip_pairs=3`.
- `native`: `n_flip_pairs=3`; two flips reported:
  - `deepseek-v41-flash` vs `glm-53-flash`: G1 `0.8333333333333333` vs `0.9166666666666667`; gold `0.8833333333333334` vs `0.8333333333333333`; `swapped=true`; bootstrap swap share `0.6205`.
  - `deepseek-v41-flash` vs `inkling-2-small`: G1 `0.8333333333333333` vs `0.9166666666666667`; gold `0.8833333333333334` vs `0.8666666666666668`; `swapped=true`; bootstrap swap share `0.3795`.
- `did` is empty for both `canonical` and `native`.

## Interpretation
The stats contain only `broad`-role models and no `exposed` role, so this panel does not identify a model trained on the home distribution and cannot directly support a contamination-inflation claim from role exposure. The hypothesis also predicts a larger drop specifically on sizes 5–6 and the novel generator, but the reported set labels do not map to sizes in the JSON, so the size-specific prediction is not directly testable from these results. Observed generator gaps are small, mostly negative, and their 95% CIs include 0. Ranking flips appear only under `native`; `canonical` reports no flips. Overall, the provided numbers do not by themselves establish the hypothesized contamination effect.