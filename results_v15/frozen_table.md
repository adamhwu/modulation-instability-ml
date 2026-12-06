| id | exp | cells | role | budget | model |
|---|---|---|---|---|---|
| BR_R6k | 2-seed | T1, T2 | best | R6k | bridge BR (2 physics × 8 heads) |
| BRknn_R6k | 2-seed | T1, T2 | runner | R6k | bridge BR (2 physics × 8 heads) + k-NN |
| P2_T1_R6k | 2-seed | T1 | baseline | R6k | paper network ×3 |
| P2_T2_R6k | 2-seed | T2 | baseline | R6k | paper network ×3 |
| T3pool_R12k | 2-seed | T3 | best | R12k | pool: E2_T3_R12k_tok2 ×4 + E2_T3_R12k_base ×4 |
| T3tok2_R12k | 2-seed | T3 | runner | R12k | E2_T3_R12k_tok2 ×4 |
| T3pool_R6k | 2-seed | T3 | runner | R6k | pool: E2_T3_R6k_tok2 ×2 + E2_T3_R6k_base ×4 |
| P2_T3_R12k | 2-seed | T3 | baseline | R12k | paper network ×3 |
| P2_T3_R6k | 2-seed | T3 | baseline | R6k | paper network ×1 |
| T4cnn_R12k | 2-seed | T4 | best | R12k | E2_T4_R12k_cnn ×2 |
| T4cnn_R6k | 2-seed | T4 | runner | R6k | E2_T4_R6k_cnn ×2 |
| P2_T4_R12k | 2-seed | T4 | baseline | R12k | paper network ×3 |
| P2_T4_R6k | 2-seed | T4 | baseline | R6k | paper network ×1 |
| T56cnn_R12k | 2-seed | T5, T6 | best | R12k | E2_T56_R12k_cnn ×2 |
| T56cnn_R6k | 2-seed | T5, T6 | runner | R6k | E2_T56_R6k_cnn ×2 |
| T6pool3_R6k | 2-seed | T6 | runner | R6k | pool: E2_T56_R6k_cnn ×2 + E2_T56_R6k_row2 ×2 + E2_T56_R6k_c1 ×2 |
| P2_T56_R12k | 2-seed | T5, T6 | baseline | R12k | paper network ×3 |
| P2_T56_R6k | 2-seed | T5, T6 | baseline | R6k | paper network ×1 |
| B4c_R28k | 4-seed | T1, T2 | best | R28k | bridge B4c (1 physics × 8 heads) |
| B4_R6k | 4-seed | T1, T2 | runner | R6k | bridge B4 (1 physics × 8 heads) |
| B4n_R6k | 4-seed | T1, T2 | runner | R6k | bridge B4n (1 physics × 4 heads) |
| P4_T1_R28k | 4-seed | T1 | baseline | R28k | paper network ×3 |
| P4_T2_R28k | 4-seed | T2 | baseline | R28k | paper network ×3 |
| P4_T1_R6k | 4-seed | T1 | baseline | R6k | paper network ×1 |
| E4_T3tok2_R12k | 4-seed | T3 | best | R12k | E4_T3_R12k_tok2 ×4 |
| E4_T3tok2_R6k | 4-seed | T3 | runner | R6k | E4_T3_R6k_tok2 ×2 |
| P4_T3_R12k | 4-seed | T3 | baseline | R12k | paper network ×3 |
| E4_T4cnn_R28k | 4-seed | T4 | best | R28k | E4_T4_R28k_cnn ×2 |
| E4_T4cnn_R12k | 4-seed | T4 | runner | R12k | E4_T4_R12k_cnn ×2 |
| E4_T4cnn_R6k | 4-seed | T4 | runner | R6k | E4_T4_R6k_cnn ×2 |
| P4_T4_R28k | 4-seed | T4 | baseline | R28k | paper network ×3 |
| P4_T4_R6k | 4-seed | T4 | baseline | R6k | paper network ×1 |
| E4_T56cnn_R6k | 4-seed | T5, T6 | best | R6k | E4_T56_R6k_cnn ×4 |
| P4_T56_R6k | 4-seed | T5, T6 | baseline | R6k | paper network ×3 |

34 entries -> C:\Users\areeb\OneDrive\Desktop\ML4SCIENCE Project\results_v15\frozen.json
