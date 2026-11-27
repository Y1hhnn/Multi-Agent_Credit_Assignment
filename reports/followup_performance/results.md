# The ten-arm performance comparison: results

Does a premium of the same size teach the team faster, or leave a better policy, when it goes to the supporter and not to the collector? Ten arms on the 40 formal seeds of Phase 5, sampled actions. Learning speed is read from each run's validation log. Final success is the selected checkpoint on 500 test maps of generator seed 1 (action seed 11), which no policy had been scored on. These estimates reuse the Phase 5 training seeds, and six of the ten arms were trained and analysed before this comparison was written.

Test maps: 500 maps, 500 distinct up to rotation, reflection and the order of the robots, 500 in the test split, 0 shared with the test maps Phase 5 scored. Their identifiers are in `test_maps.json` (digest `37543f2497319e5d`). Digest of the comparison: `fe700fd6a4d28496`.

## Decisions

Supporter minus collector at one weight on the premium, paired by seed, with 99.17% intervals (six two-sided Student-t intervals at 99.17% over seeds (95% for the family): the three contrasts on each of the two outcomes). The margin is 0.05.

| Contrast | Outcome | Mean difference | Interval | Supporter higher on | Collector higher on | Reading |
|---|---|---:|---|---:|---:|---|
| weight 0.3 | AUC to 240,000 steps | +0.005 | -0.027 to +0.037 | 21 of 40 | 19 of 40 | bounded within five points |
| weight 0.3 | Final success (selected checkpoint, test maps) | +0.002 | -0.004 to +0.009 | 23 of 40 | 15 of 40 | bounded within five points |
| weight 0.7 | AUC to 240,000 steps | +0.070 | +0.039 to +0.101 | 33 of 40 | 6 of 40 | size unresolved, supporter higher |
| weight 0.7 | Final success (selected checkpoint, test maps) | +0.025 | +0.017 to +0.034 | 39 of 40 | 1 of 40 | bounded within five points, supporter higher |
| weight 1 | AUC to 240,000 steps | +0.090 | +0.054 to +0.126 | 36 of 40 | 4 of 40 | favors the supporter |
| weight 1 | Final success (selected checkpoint, test maps) | +0.041 | +0.026 to +0.057 | 39 of 40 | 1 of 40 | size unresolved, supporter higher |

Reading: an interval wholly above +0.05 favors the supporter by a meaningful amount, one wholly below -0.05 the collector; one strictly inside plus or minus 0.05 bounds the difference within five points; otherwise the estimate is reported with its size or direction unresolved.

## The ten arms (mean and standard deviation over 40 seeds)

| Arm | Collector / supporter / off stack | AUC to 240,000 steps | Final success (selected checkpoint, test maps) | AUC to 1 million steps | Last policy, test maps | Validation, last 200,000 steps | Final success, greedy actions | Median selected checkpoint |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Equal team 2/2/2 | 2 / 2 / 2 | 0.624 (0.096) | 98.3% (0.8) | 0.909 (0.023) | 99.6% (0.1) | 99.9% (0.1) | 75.0% (6.9) | 210,000 |
| Equal pair 3/3/0 | 3 / 3 / 0 | 0.666 (0.055) | 94.4% (1.5) | 0.844 (0.014) | 88.1% (1.2) | 90.6% (1.7) | 65.3% (5.7) | 140,000 |
| Collector premium 4/2/0 | 4 / 2 / 0 | 0.577 (0.038) | 89.1% (3.3) | 0.757 (0.017) | 83.5% (2.2) | 81.8% (2.2) | 18.8% (23.7) | 110,000 |
| Supporter premium 2/4/0 | 2 / 4 / 0 | 0.667 (0.091) | 93.2% (1.5) | 0.843 (0.022) | 88.7% (1.2) | 89.8% (1.7) | 66.3% (11.2) | 140,000 |
| Collector fixed 0.3 | 2.6 / 2 / 1.4 | 0.652 (0.057) | 97.5% (1.0) | 0.897 (0.016) | 98.1% (0.5) | 98.0% (0.9) | 66.8% (18.5) | 370,000 |
| Supporter fixed 0.3 | 2 / 2.6 / 1.4 | 0.657 (0.073) | 97.8% (0.9) | 0.913 (0.017) | 98.9% (0.4) | 99.4% (0.3) | 77.1% (3.4) | 190,000 |
| Collector fixed 0.7 | 3.4 / 2 / 0.6 | 0.594 (0.052) | 92.3% (1.4) | 0.824 (0.016) | 92.5% (1.8) | 91.3% (1.7) | 58.9% (22.5) | 740,000 |
| Supporter fixed 0.7 | 2 / 3.4 / 0.6 | 0.664 (0.072) | 94.9% (1.6) | 0.875 (0.020) | 95.9% (1.0) | 96.0% (0.8) | 76.7% (7.2) | 180,000 |
| Collector adaptive | (2 + 2w) / 2 / (2 - 2w) | 0.655 (0.064) | 97.2% (1.0) | 0.895 (0.017) | 98.2% (0.5) | 97.8% (0.7) | 70.1% (12.7) | 430,000 |
| Supporter adaptive | 2 / (2 + 2w) / (2 - 2w) | 0.684 (0.077) | 97.6% (1.1) | 0.919 (0.019) | 98.7% (0.4) | 99.5% (0.3) | 77.6% (3.7) | 180,000 |

## Descriptive contrasts

Mean paired difference, first minus second, with its 95% interval. These are outside the decision family and are not adjusted for their number.

| Contrast | AUC to 240,000 steps | Final success (selected checkpoint, test maps) | AUC to 1 million steps | Last policy, test maps | Validation, last 200,000 steps | Final success, greedy actions |
|---|---:|---:|---:|---:|---:|---:|
| supporter minus collector at weight 0.3 | +0.005 (-0.018 to +0.028) | +0.002 (-0.002 to +0.007) | +0.016 (+0.010 to +0.022) | +0.008 (+0.006 to +0.010) | +0.015 (+0.012 to +0.018) | +0.103 (+0.044 to +0.162) |
| supporter minus collector at weight 0.7 | +0.070 (+0.047 to +0.093) | +0.025 (+0.019 to +0.031) | +0.051 (+0.045 to +0.058) | +0.034 (+0.027 to +0.041) | +0.048 (+0.042 to +0.054) | +0.178 (+0.104 to +0.252) |
| supporter minus collector at weight 1 | +0.090 (+0.064 to +0.116) | +0.041 (+0.030 to +0.053) | +0.086 (+0.079 to +0.094) | +0.052 (+0.044 to +0.061) | +0.079 (+0.070 to +0.089) | +0.476 (+0.397 to +0.555) |
| equal pair minus equal team | +0.041 (+0.016 to +0.066) | -0.039 (-0.044 to -0.034) | -0.065 (-0.072 to -0.058) | -0.115 (-0.119 to -0.111) | -0.093 (-0.099 to -0.088) | -0.097 (-0.121 to -0.073) |
| collector premium minus equal pair | -0.089 (-0.104 to -0.074) | -0.053 (-0.065 to -0.041) | -0.087 (-0.093 to -0.081) | -0.046 (-0.054 to -0.038) | -0.088 (-0.096 to -0.079) | -0.466 (-0.546 to -0.385) |
| supporter premium minus equal pair | +0.001 (-0.025 to +0.027) | -0.012 (-0.018 to -0.005) | -0.001 (-0.007 to +0.005) | +0.006 (+0.001 to +0.012) | -0.009 (-0.015 to -0.002) | +0.010 (-0.028 to +0.048) |
| supporter adaptive minus collector adaptive | +0.029 (+0.004 to +0.054) | +0.003 (-0.001 to +0.008) | +0.024 (+0.017 to +0.031) | +0.006 (+0.004 to +0.008) | +0.017 (+0.015 to +0.019) | +0.074 (+0.032 to +0.117) |
| collector adaptive minus collector fixed 0.3 | +0.003 (-0.016 to +0.022) | -0.003 (-0.007 to +0.002) | -0.001 (-0.007 to +0.005) | +0.001 (-0.001 to +0.003) | -0.002 (-0.005 to +0.002) | +0.033 (-0.038 to +0.103) |
| collector adaptive minus collector fixed 0.7 | +0.062 (+0.047 to +0.077) | +0.049 (+0.045 to +0.054) | +0.071 (+0.065 to +0.077) | +0.057 (+0.052 to +0.062) | +0.065 (+0.060 to +0.071) | +0.112 (+0.032 to +0.193) |
| supporter adaptive minus supporter fixed 0.3 | +0.027 (+0.004 to +0.050) | -0.002 (-0.007 to +0.003) | +0.006 (+0.001 to +0.012) | -0.001 (-0.004 to +0.001) | +0.001 (-0.001 to +0.002) | +0.004 (-0.013 to +0.021) |
| supporter adaptive minus supporter fixed 0.7 | +0.020 (+0.006 to +0.035) | +0.027 (+0.022 to +0.033) | +0.044 (+0.039 to +0.049) | +0.029 (+0.026 to +0.032) | +0.034 (+0.032 to +0.037) | +0.009 (-0.015 to +0.033) |

## The adaptive arms' weight on the premium

| Arm | Mean over the checkpoints to 240,000 steps | After them | Over training |
|---|---:|---:|---:|
| Collector adaptive | 0.435 | 0.312 | 0.341 |
| Supporter adaptive | 0.425 | 0.306 | 0.334 |

Both follow one rule: the weight starts at 0.7 and falls with training success, toward 0.3 at full success. The weight is logged at every checkpoint after step zero.

![Validation success of all ten strategies on the same axes](ten_arm_learning_curves.png)

![Validation success by premium weight](learning_curves.png)

![The adaptive arms' weights](adaptive_weights.png)

Per-seed values are in `summary.json` and `runs.csv`, and one row per test episode in `test_episodes.csv.gz`.
