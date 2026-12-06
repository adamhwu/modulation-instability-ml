# v15 final tables (DRY: VAL sets; scored 2026-12-05 17:22:15; C1 %, 95% bootstrap intervals)

## 2-seed, val

| cell | paper | model | role | budget | C1 % | 95% interval | n | notes |
|---|---|---|---|---|---|---|---|---|
| Seeds → spectrum | 4.1 | BR_R6k | best | R6k | 3.44 | 3.36–3.52 | 1000 |  |
| Seeds → map | 8.1 | BR_R6k | best | R6k | 7.16 | 7.04–7.26 | 1000 |  |
| Spectrum → map | 4.0 | T3pool_R6k | runner | R6k | 4.72 | 4.61–4.83 | 1000 |  |
| Map → spectrum | 0.9 | T4cnn_R6k | best | R6k | 0.98 | 0.94–1.01 | 1000 |  |
|  |  | T4base_R6k | baseline | R6k | 1.44 | 1.40–1.49 | 1000 |  |
| Map → wavelengths | 4.9 | T56base_R6k | best | R6k | 6.01 | 5.68–6.36 | 1000 | 301 pm |
| Map → phase (÷360°) | 7.3 | T56base_R6k | best | R6k | 8.31 | 7.76–8.81 | 1000 | 29.9° |

## Paired differences (C1 points; model − same-budget baseline; 95% interval)

- T4cnn_R6k|T4|val - T4base_R6k: -0.47 [-0.49, -0.44]
