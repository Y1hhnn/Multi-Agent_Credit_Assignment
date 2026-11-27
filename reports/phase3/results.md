# Scenario A results: development runs on held-out validation maps

Maps: 200, never used to score a checkpoint. Seeds: 101, 102, 103. Each run trained for 1,000,000 steps and is scored with its last policy.
Script: 100.0% in 9.6 steps. Random actions: 2 of 200 (upper 95% bound 3.6%).
Gate G3 (implicit, closer starts): median 99.5% against a target of 80.0%, every seed above the random bound: yes. Passed.

## Closer starts for the first 200,000 steps

| Method | Seed | Success, sampled | Success, greedy | AUC | First checkpoint at 80% | Steps relative to the script | Pickups per meeting | Supporter left after meeting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Implicit 3 / 3 | 101 | 99.5% | 96.0% | 0.904 | 80,000 | 1.13 | 100.0% | 0.0% |
| Implicit 3 / 3 | 102 | 99.5% | 97.5% | 0.919 | 80,000 | 1.14 | 100.0% | 0.0% |
| Implicit 3 / 3 | 103 | 100.0% | 96.0% | 0.906 | 80,000 | 1.15 | 100.0% | 0.5% |
| Explicit 4 / 2 | 101 | 85.5% | 41.0% | 0.786 | 200,000 | 2.94 | 91.9% | 35.0% |
| Explicit 4 / 2 | 102 | 86.0% | 46.5% | 0.790 | 240,000 | 3.30 | 97.2% | 29.5% |
| Explicit 4 / 2 | 103 | 85.5% | 55.5% | 0.808 | 260,000 | 2.31 | 90.0% | 31.0% |

## Starts anywhere throughout

| Method | Seed | Success, sampled | Success, greedy | AUC | First checkpoint at 80% | Steps relative to the script | Pickups per meeting | Supporter left after meeting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Implicit 3 / 3 | 101 | 99.5% | 96.5% | 0.883 | 100,000 | 1.13 | 100.0% | 0.0% |
| Implicit 3 / 3 | 102 | 99.0% | 95.0% | 0.856 | 140,000 | 1.09 | 100.0% | 0.0% |
| Implicit 3 / 3 | 103 | 100.0% | 94.5% | 0.862 | 140,000 | 1.09 | 100.0% | 0.5% |
| Explicit 4 / 2 | 101 | 89.5% | 60.0% | 0.779 | 200,000 | 2.78 | 96.8% | 33.0% |
| Explicit 4 / 2 | 102 | 91.0% | 55.0% | 0.748 | 300,000 | 2.42 | 95.8% | 37.5% |
| Explicit 4 / 2 | 103 | 86.5% | 53.0% | 0.745 | 180,000 | 2.73 | 94.5% | 34.0% |
