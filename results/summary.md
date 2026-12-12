# 2605.24666 — Ramachandran three-well benchmark (Table 1)

Verdict: **verified**. Released code, 20 trajectories x 100,000 frames, 196-observable
dictionary (paper text says 236 — see deviations), alpha=0.85, PPR seeded at the 4 state
coordinates. Ratio = method one-step MSE / same-trajectory random-ordering MSE, mean ± SD
over 20 seeds.

| Method | N | Paper | Ours | z (in paper SDs) |
|---|---|---|---|---|
| PPR | 5 | 0.30 ± 0.04 | 0.295 ± 0.045 | -0.14 |
| PPR | 10 | 0.38 ± 0.06 | 0.376 ± 0.066 | -0.06 |
| PPR | 20 | 0.55 ± 0.08 | 0.519 ± 0.074 | -0.39 |
| PCCA+ | 5 | 0.68 ± 0.11 | 0.668 ± 0.089 | -0.11 |
| PCCA+ | 10 | 0.77 ± 0.14 | 0.776 ± 0.126 | +0.05 |
| PCCA+ | 20 | 0.99 ± 0.16 | 0.938 ± 0.141 | -0.33 |
| PR | 5 | 1.09 ± 0.18 | 1.023 ± 0.136 | -0.37 |
| PR | 10 | 1.18 ± 0.21 | 1.068 ± 0.170 | -0.53 |
| PR | 20 | 1.33 ± 0.22 | 0.973 ± 0.146 | -1.62 |
| TICA | 5 | 0.94 ± 0.15 | 1.007 ± 0.156 | +0.45 |
| TICA | 10 | 1.06 ± 0.19 | 1.071 ± 0.182 | +0.06 |
| TICA | 20 | 1.44 ± 0.24 | 1.125 ± 0.201 | -1.31 |

Paired per-seed comparison PPR vs PCCA+ (n=20):
- N=5: 0.295 ± 0.045 vs 0.668 ± 0.089, mean gap 0.373 ± 0.051, t=31.8, Wilcoxon p=1.9e-06 (minimum attainable at n=20), PPR wins 20/20
- N=10: 0.376 ± 0.066 vs 0.776 ± 0.126, mean gap 0.400 ± 0.067, t=25.9, Wilcoxon p=1.9e-06, PPR wins 20/20
- N=20: 0.519 ± 0.074 vs 0.938 ± 0.141, mean gap 0.419 ± 0.077, t=23.7, Wilcoxon p=1.9e-06, PPR wins 20/20

Falsification tests: PPR N=5 = 0.295 < 0.5 ✓; PPR below PCCA+ by >7 SD at N=5 and >6 SD
at N=10 ✓ → not falsified.

## Deviations
- Released code builds 196 observables, paper says 236 (pruning documented in README; the
  evaluator rejects 236-observable caches). Numbers still match the paper.
- M = 79,999 training pairs per trajectory (paper: 1e5).
- Random baseline is one permutation per trajectory, matching the authors' "20 random seeds".
- Full run used 8 CPU across shards.
- Two sharded runs (4 shards and 2 shards) are bit-identical per seed, so sharding is exact.
