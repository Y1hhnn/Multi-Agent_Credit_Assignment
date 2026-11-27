# Scenario C: the ten reward schedules compared

Ten schedules on seeds 4001–4040, 40 seeds each, trained for one million steps with the baseline's curriculum. Each last policy played 1,000 test maps of generator seed 0 (digest `d9279f3d24ef21f5`) once with sampled actions, every robot starting on the ground: 400,000 episodes. Protocol digest `c4aa9f1913e15c1b`.

![Median validation curves of the ten schedules and the nine decision intervals](comparison.png)

## The nine decisions

Each is the first schedule minus the second, paired by seed, with a two-sided Student-t interval at 99.44% so that the nine share 95%. Early AUC is the validation AUC to 240,000 steps. Final success is in percentage points.

| Decision | Difference | Outcome | First | Second | Mean difference and interval | Reading |
|---|---|---|---:|---:|---|---|
| Direction, weight 0.3, early AUC | Supporter fixed 0.3 minus collector fixed 0.3 | early AUC | 0.493 | 0.551 | −0.058 (−0.078 to −0.038) | **size unresolved, collector higher** |
| Direction, weight 0.7, early AUC | Supporter fixed 0.7 minus collector fixed 0.7 | early AUC | 0.438 | 0.514 | −0.076 (−0.097 to −0.055) | **favors the collector** |
| Direction, weight 1, early AUC | Supporter premium minus collector premium | early AUC | 0.392 | 0.453 | −0.060 (−0.083 to −0.037) | **size unresolved, collector higher** |
| Direction, weight 0.3, final success | Supporter fixed 0.3 minus collector fixed 0.3 | final success | 98.9% | 97.4% | +1.45 (+1.05 to +1.86) | **bounded within five points, supporter higher** |
| Direction, weight 0.7, final success | Supporter fixed 0.7 minus collector fixed 0.7 | final success | 97.5% | 91.8% | +5.73 (+4.66 to +6.81) | **size unresolved, supporter higher** |
| Direction, weight 1, final success | Supporter premium minus collector premium | final success | 95.5% | 84.1% | +11.40 (+9.48 to +13.32) | **favors the supporter** |
| Accelerates | Supporter adaptive, annealed minus equal team | early AUC | 0.484 | 0.519 | −0.035 (−0.053 to −0.017) | **not supported: the annealed arm learns more slowly** |
| Preserves | Supporter adaptive, annealed minus equal team | final success | 99.2% | 99.3% | −0.08 (−0.20 to +0.04) | **preserved** |
| Removing the premium helps | Supporter adaptive, annealed minus supporter adaptive | final success | 99.2% | 98.8% | +0.37 (+0.19 to +0.55) | **supported** |

The direction contrasts are read against a margin of 0.05: on each of the two outcomes, an interval wholly above +0.05 favors the supporter by a meaningful amount, one wholly below -0.05 the collector; one strictly inside plus or minus 0.05 bounds the difference within five points; otherwise the estimate is reported with its size or direction unresolved.

## By schedule

Means over the seeds, with the standard deviation over seeds in brackets. Payouts are top / middle / base.

| Schedule | Payout | AUC to 240,000 | Final success, test maps | AUC from 100,000 to 240,000 | AUC to 400,000 | AUC to 1,000,000 |
|---|---|---:|---:|---:|---:|---:|
| Equal team | 2 / 2 / 2 | 0.519 (0.026) | 99.3% (0.2) | 0.828 (0.025) | 0.700 (0.017) | 0.879 (0.007) |
| Collector premium | 3 / 1.5 / 1.5 | 0.453 (0.039) | 84.1% (3.9) | 0.653 (0.047) | 0.582 (0.029) | 0.740 (0.021) |
| Collector fixed 0.7 | 2.7 / 1.65 / 1.65 | 0.514 (0.036) | 91.8% (2.2) | 0.752 (0.037) | 0.650 (0.023) | 0.812 (0.011) |
| Collector fixed 0.3 | 2.3 / 1.85 / 1.85 | 0.551 (0.038) | 97.4% (0.8) | 0.839 (0.032) | 0.706 (0.024) | 0.872 (0.011) |
| Collector adaptive | (2 + w) / (2 - w/2) / (2 - w/2) | 0.556 (0.036) | 97.2% (0.8) | 0.836 (0.033) | 0.708 (0.022) | 0.873 (0.011) |
| Supporter premium | 1 / 2.5 / 2.5 | 0.392 (0.028) | 95.5% (0.7) | 0.642 (0.041) | 0.578 (0.022) | 0.810 (0.013) |
| Supporter fixed 0.7 | 1.3 / 2.35 / 2.35 | 0.438 (0.022) | 97.5% (0.6) | 0.709 (0.030) | 0.622 (0.013) | 0.841 (0.006) |
| Supporter fixed 0.3 | 1.7 / 2.15 / 2.15 | 0.493 (0.026) | 98.9% (0.3) | 0.795 (0.032) | 0.675 (0.018) | 0.868 (0.008) |
| Supporter adaptive | (2 - w) / (2 + w/2) / (2 + w/2) | 0.482 (0.024) | 98.8% (0.4) | 0.779 (0.030) | 0.667 (0.018) | 0.865 (0.007) |
| Supporter adaptive, annealed | (2 - fw) / (2 + fw/2) / (2 + fw/2) | 0.484 (0.025) | 99.2% (0.2) | 0.782 (0.033) | 0.677 (0.016) | 0.870 (0.007) |

## Descriptive contrasts

Outside the nine decisions: mean paired differences with unadjusted 95% intervals. Final success is in points.

| Contrast | AUC to 240,000 | Final success, test maps | AUC from 100,000 to 240,000 | AUC to 400,000 | AUC to 1,000,000 |
|---|---|---|---|---|---|
| Collector premium minus equal team | −0.066 (−0.079 to −0.053) | −15.19 (−16.45 to −13.94) | −0.176 (−0.192 to −0.159) | −0.118 (−0.127 to −0.109) | −0.140 (−0.147 to −0.133) |
| Collector fixed 0.7 minus equal team | −0.005 (−0.018 to +0.008) | −7.51 (−8.22 to −6.79) | −0.076 (−0.091 to −0.062) | −0.050 (−0.058 to −0.041) | −0.067 (−0.071 to −0.063) |
| Collector fixed 0.3 minus equal team | +0.032 (+0.022 to +0.043) | −1.90 (−2.16 to −1.63) | +0.010 (−0.001 to +0.022) | +0.006 (−0.002 to +0.013) | −0.007 (−0.011 to −0.004) |
| Collector adaptive minus equal team | +0.037 (+0.025 to +0.049) | −2.08 (−2.37 to −1.79) | +0.007 (−0.004 to +0.019) | +0.008 (+0.000 to +0.016) | −0.006 (−0.010 to −0.003) |
| Supporter premium minus equal team | −0.126 (−0.138 to −0.115) | −3.79 (−4.01 to −3.58) | −0.186 (−0.201 to −0.171) | −0.122 (−0.130 to −0.114) | −0.069 (−0.074 to −0.065) |
| Supporter fixed 0.7 minus equal team | −0.081 (−0.092 to −0.070) | −1.77 (−1.98 to −1.57) | −0.119 (−0.132 to −0.105) | −0.078 (−0.085 to −0.070) | −0.039 (−0.042 to −0.036) |
| Supporter fixed 0.3 minus equal team | −0.026 (−0.036 to −0.016) | −0.44 (−0.55 to −0.33) | −0.033 (−0.045 to −0.022) | −0.025 (−0.031 to −0.018) | −0.011 (−0.014 to −0.008) |
| Supporter adaptive minus equal team | −0.036 (−0.048 to −0.024) | −0.45 (−0.59 to −0.31) | −0.050 (−0.064 to −0.035) | −0.033 (−0.042 to −0.024) | −0.015 (−0.018 to −0.011) |
| Supporter adaptive, annealed minus equal team | −0.035 (−0.047 to −0.022) | −0.08 (−0.16 to +0.00) | −0.047 (−0.062 to −0.032) | −0.023 (−0.031 to −0.015) | −0.009 (−0.013 to −0.006) |
| Collector adaptive minus collector fixed 0.3 | +0.005 (−0.010 to +0.019) | −0.19 (−0.53 to +0.15) | −0.003 (−0.017 to +0.011) | +0.003 (−0.007 to +0.012) | +0.001 (−0.003 to +0.005) |
| Supporter adaptive minus supporter fixed 0.3 | −0.011 (−0.023 to +0.002) | −0.01 (−0.15 to +0.13) | −0.016 (−0.032 to −0.001) | −0.008 (−0.017 to +0.000) | −0.004 (−0.007 to +0.000) |

## Towers on the scored maps

Episodes summed over the seeds. A tower is formed when one robot stands beneath the target and another on its back. A loaded base cannot move, so a tower that comes apart is the middle robot leaving. Failures are filed under the first milestone they missed.

| Schedule | Episodes | Tower formed | Pickup given a tower | Episodes in which a tower came apart | No base | No tower | No arrival | No pickup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal team | 40,000 | 99.5% | 99.8% | 201 (0.5%) | 63 | 139 | 77 | 1 |
| Collector premium | 40,000 | 91.8% | 91.6% | 14,975 (37.4%) | 450 | 2,819 | 1,057 | 2,031 |
| Collector fixed 0.7 | 40,000 | 95.6% | 96.0% | 13,878 (34.7%) | 346 | 1,427 | 742 | 768 |
| Collector fixed 0.3 | 40,000 | 98.5% | 98.9% | 10,614 (26.5%) | 215 | 391 | 386 | 46 |
| Collector adaptive | 40,000 | 98.5% | 98.7% | 11,808 (29.5%) | 206 | 384 | 473 | 50 |
| Supporter premium | 40,000 | 96.2% | 99.3% | 35 (0.1%) | 118 | 1,391 | 281 | 7 |
| Supporter fixed 0.7 | 40,000 | 97.9% | 99.6% | 39 (0.1%) | 81 | 756 | 144 | 8 |
| Supporter fixed 0.3 | 40,000 | 99.1% | 99.7% | 55 (0.1%) | 36 | 318 | 101 | 2 |
| Supporter adaptive | 40,000 | 99.1% | 99.8% | 42 (0.1%) | 45 | 325 | 87 | 3 |
| Supporter adaptive, annealed | 40,000 | 99.4% | 99.8% | 215 (0.5%) | 60 | 161 | 88 | 2 |

## Weights of the adaptive schedules

Mean weight on the premium over the training updates up to 240,000 steps and after them.

| Schedule | In the window | After it |
|---|---:|---:|
| Collector adaptive | 0.407 | 0.312 |
| Supporter adaptive | 0.422 | 0.306 |
| Supporter adaptive, annealed | 0.341 | 0.000 |
