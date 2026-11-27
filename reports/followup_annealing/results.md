# The annealing experiment: results

Can an early supporter premium accelerate learning while preserving the final success rate of equal team pay? Three arms, 40 seeds each, sampled actions, 1,000 test maps of generator seed 2. Digest of the protocol: `315a1f607a4eddce`.

## Decisions

Paired differences over seeds with two-sided Student-t intervals at 98.33%. Areas are in units of validation success, and success rates in percentage points.

| Decision | Difference and outcome | Mean | Paired SD | Interval | First arm higher on | Read against | Verdict |
|---|---|---:|---:|---|---:|---:|---|
| accelerates | annealed minus equal_team, early auc | +0.063 | 0.069 | +0.035 to +0.090 | 35 of 40 | +0.000 | **supported** |
| preserves | annealed minus equal_team, last policy, test maps | +0.02 | 0.19 | -0.06 to +0.10 | 15 of 40 | -0.50 | **preserved** |
| removing the premium helps | annealed minus supporter_adaptive, last policy, test maps | +0.93 | 0.49 | +0.73 to +1.12 | 40 of 40 | +0.00 | **supported** |

Readings: accelerates: supported when the whole interval lies above zero; the size is reported beside it. preserves: preserved when the whole interval lies above -0.5 points; not preserved when it lies wholly below; otherwise inconclusive. removing the premium helps: supported when the whole interval lies above zero.

## The three arms (mean and standard deviation over 40 seeds)

| Arm | Early AUC | Last policy, test maps | Selected checkpoint, test maps | AUC to 1 million steps | Validation, last 200,000 steps |
|---|---:|---:|---:|---:|---:|
| Annealed | 0.700 (0.092) | 99.75% (0.14) | 98.39% (0.84) | 0.928 (0.022) | 99.98% (0.05) |
| Supporter adaptive | 0.697 (0.092) | 98.83% (0.51) | 97.69% (0.91) | 0.922 (0.021) | 99.45% (0.38) |
| Equal team 2/2/2 | 0.638 (0.096) | 99.73% (0.12) | 98.70% (0.63) | 0.912 (0.023) | 99.94% (0.10) |

## Beside the decisions

Mean paired differences with 95% intervals, not adjusted for their number.

| Contrast | Early AUC | Last policy, test maps | Selected checkpoint, test maps | AUC to 1 million steps | Validation, last 200,000 steps |
|---|---:|---:|---:|---:|---:|
| annealed minus equal team | +0.063 (+0.041 to +0.085) | +0.02 (-0.04 to +0.08) | -0.30 (-0.65 to +0.05) | +0.016 (+0.010 to +0.021) | +0.03 (-0.01 to +0.07) |
| annealed minus supporter adaptive | +0.004 (+0.003 to +0.005) | +0.93 (+0.77 to +1.08) | +0.70 (+0.38 to +1.02) | +0.006 (+0.005 to +0.006) | +0.52 (+0.40 to +0.64) |

- Through step 120,000 the annealed run equals the supporter-adaptive run of its seed in every log line and saved policy for 40 of 40 seeds (2,680 log lines and 280 policies compared).
- The effective weight, averaged over seeds, at 20,000, 120,000, 180,000, 240,000 and one million steps: annealed 0.69, 0.34, 0.15, 0.00, 0.00; supporter adaptive 0.69, 0.34, 0.31, 0.31, 0.31.

![Validation success, effective weight and the paired differences](annealing.png)

Per-seed values are in `summary.json`, and one row per test episode in `test_episodes.csv.gz`.
