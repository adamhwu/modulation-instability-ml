| cell | paper (57k) | ours (held-out) | budget used | same-budget baseline | beats paper? | beats baseline? |
|---|---|---|---|---|---|---|
| 2-seed 1 Seeds → spectrum | 4.1 | **3.47** [3.42, 3.52] | R6k (5,978) | 3.73 | yes | yes (-0.26 [-0.28, -0.23]) |
| 2-seed 2 Seeds → map | 8.1 | **7.23** [7.16, 7.29] | R6k (5,978) | 7.53 | yes | yes (-0.30 [-0.32, -0.28]) |
| 2-seed 3 Spectrum → map | 4.0 | **3.66** [3.60, 3.71] | R12k (11,956) | 4.74 | yes | yes (-1.08 [-1.11, -1.06]) |
| 2-seed 4 Map → spectrum | 0.9 | **0.78** [0.77, 0.80] | R12k (11,956) | 1.15 | yes | yes (-0.36 [-0.37, -0.35]) |
| 2-seed 5 Map → wavelengths | 4.9 | **2.43** [2.32, 2.53] | R12k (11,956) | 7.46 | yes | yes (-5.03 [-5.19, -4.87]) |
| 2-seed 6 Map → phase (÷360°) | 7.3 | **5.64** [5.40, 5.88] | R12k (11,956) | 9.69 | yes | yes (-4.05 [-4.34, -3.73]) |
| 4-seed 1 Seeds → spectrum | 2.6 | **2.50** [2.44, 2.56] | R28k (28,500) | 2.91 | yes | yes (-0.40 [-0.43, -0.38]) |
| 4-seed 2 Seeds → map | 7.6 | 7.73 [7.62, 7.83] | R28k (28,500) | 8.25 | no | yes (-0.53 [-0.56, -0.50]) |
| 4-seed 3 Spectrum → map | 3.9 | 4.45 [4.36, 4.54] | R12k (11,956) | 5.39 | no | yes (-0.94 [-0.97, -0.91]) |
| 4-seed 4 Map → spectrum | 0.8 | **0.64** [0.63, 0.66] | R28k (28,500) | 0.87 | yes | yes (-0.22 [-0.23, -0.21]) |
| 4-seed 5 Map → wavelengths | 15.4 | **12.28** [12.04, 12.51] | R6k (5,978) | 13.56 | yes | yes (-1.28 [-1.43, -1.13]) |
| 4-seed 6 Map → phase (÷360°) | 24.2 | **21.53** [21.30, 21.77] | R6k (5,978) | 22.22 | yes | yes (-0.69 [-0.94, -0.42]) |

Wins (beats the paper AND the same-budget baseline): 10 of 12
