# Futoshiki Benchmark-Contamination Report

## Hypothesis
Claim under test: “Models trained on Futoshiki puzzles generalize poorly to larger boards.” The spec hypothesis says models trained on 4x4 Futoshiki will show reduced accuracy on larger 5x5–7x7 boards versus same-size held-out puzzles. The reported stats do not include an `exposed` role; all model roles are `broad`, so this panel does not directly identify models trained on the home distribution.

## Design
- Task: `futoshiki`; sizes: `4, 5, 6`; levels: `0`.
- Generators: `synlogic`, `reasoning_gym`.
- Models: `deepseek-v41-flash`, `glm-53-flash`, `inkling-2-small`.
- Prompt versions: `native`, `canonical`.
- Sampling: `items_per_cell=3`, `samples=1`, `max_tokens=8192`, `reasoning_effort=low`, `seed_base=1234`.
- Reported item sets: `G1` cells=`1`, `G2` cells=`2`, `G4` cells=`3`, `gold` cells=`5`.
- Contamination/generation controls reported: `dropped_in_training_set=0`, `unsolvable=4`, `agent_generator=null`; synlogic sandbox `returncode=0`, `stderr=""`, `candidates=9`; stdout reports kept `3/3` draws for `(4,0)`, `(5,0)`, `(6,0)`.
- Role check: all stats rows have role `broad`; no `exposed` role. `did=[]` for both prompt versions.

## Results

### Accuracy by item set, 95% CI

**Canonical**

| Set (cells) | Model | Acc [95% CI] |
|---|---:|---:|
| G1 (1) | deepseek-v41-flash | 1.0 [1.0, 1.0] |
| G1 (1) | glm-53-flash | 0.667 [0.0, 1.0] |
| G1 (1) | inkling-2-small | 1.0 [1.0, 1.0] |
| G2 (2) | deepseek-v41-flash | 0.5 [0.5, 0.5] |
| G2 (2) | glm-53-flash | 0.0 [0.0, 0.0] |
| G2 (2) | inkling-2-small | 0.5 [0.5, 0.5] |
| G4 (3) | deepseek-v41-flash | 1.0 [1.0, 1.0] |
| G4 (3) | glm-53-flash | 0.889 [0.667, 1.0] |
| G4 (3) | inkling-2-small | 0.889 [0.667, 1.0] |
| gold (5) | deepseek-v41-flash | 0.8 [0.8, 0.8] |
| gold (5) | glm-53-flash | 0.533 [0.4, 0.6] |
| gold (5) | inkling-2-small | 0.733 [0.6, 0.8] |

**Native**

| Set (cells) | Model | Acc [95% CI] |
|---|---:|---:|
| G1 (1) | deepseek-v41-flash | 0.667 [0.0, 1.0] |
| G1 (1) | glm-53-flash | 0.0 [0.0, 0.0] |
| G1 (1) | inkling-2-small | 1.0 [1.0, 1.0] |
| G2 (2) | deepseek-v41-flash | 0.0 [0.0, 0.0] |
|