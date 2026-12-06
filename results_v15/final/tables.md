# v15 final tables (held-out; scored 2026-12-06 00:13:06; C1 %, 95% bootstrap intervals)

## 2-seed, P3k

| cell | paper | model | role | budget | C1 % | 95% interval | n | notes |
|---|---|---|---|---|---|---|---|---|
| Seeds → spectrum | 4.1 | BR_R6k | best | R6k | 3.47 | 3.42–3.52 | 3000 |  |
|  |  | BRknn_R6k | runner | R6k | 3.46 | 3.41–3.51 | 3000 |  |
|  |  | P2_T1_R6k | baseline | R6k | 3.73 | 3.68–3.78 | 3000 |  |
| Seeds → map | 8.1 | BR_R6k | best | R6k | 7.23 | 7.16–7.29 | 3000 |  |
|  |  | BRknn_R6k | runner | R6k | 7.15 | 7.08–7.21 | 3000 |  |
|  |  | P2_T2_R6k | baseline | R6k | 7.53 | 7.46–7.59 | 3000 |  |
| Spectrum → map | 4.0 | T3pool_R12k | best | R12k | 3.66 | 3.60–3.71 | 3000 |  |
|  |  | T3tok2_R12k | runner | R12k | 3.72 | 3.67–3.78 | 3000 |  |
|  |  | T3pool_R6k | runner | R6k | 4.28 | 4.22–4.34 | 3000 |  |
|  |  | P2_T3_R12k | baseline | R12k | 4.74 | 4.68–4.80 | 3000 |  |
|  |  | P2_T3_R6k | baseline | R6k | 5.85 | 5.78–5.93 | 3000 |  |
| Map → spectrum | 0.9 | T4cnn_R12k | best | R12k | 0.78 | 0.77–0.80 | 3000 |  |
|  |  | T4cnn_R6k | runner | R6k | 0.97 | 0.95–0.99 | 3000 |  |
|  |  | P2_T4_R12k | baseline | R12k | 1.15 | 1.13–1.17 | 3000 |  |
|  |  | P2_T4_R6k | baseline | R6k | 1.55 | 1.52–1.57 | 3000 |  |
| Map → wavelengths | 4.9 | T56cnn_R12k | best | R12k | 2.43 | 2.32–2.53 | 3000 | 121 pm |
|  |  | T56cnn_R6k | runner | R6k | 3.62 | 3.47–3.76 | 3000 | 181 pm |
|  |  | P2_T56_R12k | baseline | R12k | 7.46 | 7.27–7.64 | 3000 | 373 pm |
|  |  | P2_T56_R6k | baseline | R6k | 9.58 | 9.35–9.81 | 3000 | 479 pm |
| Map → phase (÷360°) | 7.3 | T56cnn_R12k | best | R12k | 5.64 | 5.40–5.88 | 3000 | 20.3° |
|  |  | T6pool3_R6k | runner | R6k | 7.30 | 7.02–7.58 | 3000 | 26.3° |
|  |  | T56cnn_R6k | runner | R6k | 7.53 | 7.22–7.83 | 3000 | 27.1° |
|  |  | P2_T56_R12k | baseline | R12k | 9.69 | 9.34–10.04 | 3000 | 34.9° |
|  |  | P2_T56_R6k | baseline | R6k | 12.41 | 11.99–12.81 | 3000 | 44.7° |

## 2-seed, band

| cell | paper | model | role | budget | C1 % | 95% interval | n | notes |
|---|---|---|---|---|---|---|---|---|
| Seeds → spectrum | 4.1 | BR_R6k | best | R6k | 4.14 | 4.05–4.24 | 1000 |  |
|  |  | BRknn_R6k | runner | R6k | 4.15 | 4.06–4.25 | 1000 |  |
|  |  | P2_T1_R6k | baseline | R6k | 4.97 | 4.85–5.08 | 1000 |  |
| Seeds → map | 8.1 | BR_R6k | best | R6k | 7.35 | 7.25–7.46 | 1000 |  |
|  |  | BRknn_R6k | runner | R6k | 7.36 | 7.26–7.47 | 1000 |  |
|  |  | P2_T2_R6k | baseline | R6k | 8.29 | 8.19–8.41 | 1000 |  |

## 4-seed, P3k4

| cell | paper | model | role | budget | C1 % | 95% interval | n | notes |
|---|---|---|---|---|---|---|---|---|
| Seeds → spectrum | 2.6 | B4c_R28k | best | R28k | 2.50 | 2.44–2.56 | 3000 |  |
|  |  | B4_R6k | runner | R6k | 2.83 | 2.77–2.88 | 3000 |  |
|  |  | B4n_R6k | runner | R6k | 2.91 | 2.86–2.96 | 3000 |  |
|  |  | P4_T1_R28k | baseline | R28k | 2.91 | 2.85–2.96 | 3000 |  |
|  |  | P4_T1_R6k | baseline | R6k | 3.59 | 3.54–3.64 | 3000 |  |
| Seeds → map | 7.6 | B4c_R28k | best | R28k | 7.73 | 7.62–7.83 | 3000 |  |
|  |  | B4n_R6k | runner | R6k | 8.49 | 8.40–8.58 | 3000 |  |
|  |  | B4_R6k | runner | R6k | 8.59 | 8.51–8.68 | 3000 |  |
|  |  | P4_T2_R28k | baseline | R28k | 8.25 | 8.16–8.34 | 3000 |  |
| Spectrum → map | 3.9 | E4_T3tok2_R12k | best | R12k | 4.45 | 4.36–4.54 | 3000 |  |
|  |  | E4_T3tok2_R6k | runner | R6k | 4.94 | 4.85–5.04 | 3000 |  |
|  |  | P4_T3_R12k | baseline | R12k | 5.39 | 5.30–5.48 | 3000 |  |
| Map → spectrum | 0.8 | E4_T4cnn_R28k | best | R28k | 0.64 | 0.63–0.66 | 3000 |  |
|  |  | E4_T4cnn_R12k | runner | R12k | 0.78 | 0.76–0.80 | 3000 |  |
|  |  | E4_T4cnn_R6k | runner | R6k | 0.92 | 0.89–0.94 | 3000 |  |
|  |  | P4_T4_R28k | baseline | R28k | 0.87 | 0.85–0.89 | 3000 |  |
|  |  | P4_T4_R6k | baseline | R6k | 1.31 | 1.28–1.34 | 3000 |  |
| Map → wavelengths | 15.4 | E4_T56cnn_R6k | best | R6k | 12.28 | 12.04–12.51 | 3000 | 614 pm |
|  |  | P4_T56_R6k | baseline | R6k | 13.56 | 13.34–13.78 | 3000 | 678 pm |
| Map → phase (÷360°) | 24.2 | E4_T56cnn_R6k | best | R6k | 21.53 | 21.30–21.77 | 3000 | 77.5° |
|  |  | P4_T56_R6k | baseline | R6k | 22.22 | 21.99–22.45 | 3000 | 80.0° |

## Paired differences (C1 points; model − same-budget baseline; 95% interval)

- B4_R6k|T1|P3k4 - P4_T1_R6k: -0.76 [-0.80, -0.73]
- B4c_R28k|T1|P3k4 - P4_T1_R28k: -0.40 [-0.43, -0.38]
- B4c_R28k|T2|P3k4 - P4_T2_R28k: -0.53 [-0.56, -0.50]
- B4n_R6k|T1|P3k4 - P4_T1_R6k: -0.68 [-0.71, -0.65]
- BR_R6k|T1|P3k - P2_T1_R6k: -0.26 [-0.28, -0.23]
- BR_R6k|T1|band - P2_T1_R6k: -0.82 [-0.90, -0.74]
- BR_R6k|T2|P3k - P2_T2_R6k: -0.30 [-0.32, -0.28]
- BR_R6k|T2|band - P2_T2_R6k: -0.94 [-0.99, -0.90]
- BRknn_R6k|T1|P3k - P2_T1_R6k: -0.27 [-0.30, -0.24]
- BRknn_R6k|T1|band - P2_T1_R6k: -0.81 [-0.89, -0.73]
- BRknn_R6k|T2|P3k - P2_T2_R6k: -0.38 [-0.40, -0.36]
- BRknn_R6k|T2|band - P2_T2_R6k: -0.93 [-0.98, -0.89]
- E4_T3tok2_R12k|T3|P3k4 - P4_T3_R12k: -0.94 [-0.97, -0.91]
- E4_T4cnn_R28k|T4|P3k4 - P4_T4_R28k: -0.22 [-0.23, -0.21]
- E4_T4cnn_R6k|T4|P3k4 - P4_T4_R6k: -0.39 [-0.41, -0.38]
- E4_T56cnn_R6k|T5|P3k4 - P4_T56_R6k: -1.28 [-1.43, -1.13]
- E4_T56cnn_R6k|T6|P3k4 - P4_T56_R6k: -0.69 [-0.94, -0.42]
- T3pool_R12k|T3|P3k - P2_T3_R12k: -1.08 [-1.11, -1.06]
- T3pool_R6k|T3|P3k - P2_T3_R6k: -1.58 [-1.61, -1.55]
- T3tok2_R12k|T3|P3k - P2_T3_R12k: -1.01 [-1.04, -0.99]
- T4cnn_R12k|T4|P3k - P2_T4_R12k: -0.36 [-0.37, -0.35]
- T4cnn_R6k|T4|P3k - P2_T4_R6k: -0.58 [-0.59, -0.56]
- T56cnn_R12k|T5|P3k - P2_T56_R12k: -5.03 [-5.19, -4.87]
- T56cnn_R12k|T6|P3k - P2_T56_R12k: -4.05 [-4.34, -3.73]
- T56cnn_R6k|T5|P3k - P2_T56_R6k: -5.96 [-6.15, -5.75]
- T56cnn_R6k|T6|P3k - P2_T56_R6k: -4.88 [-5.27, -4.51]
- T6pool3_R6k|T6|P3k - P2_T56_R6k: -5.11 [-5.48, -4.75]
