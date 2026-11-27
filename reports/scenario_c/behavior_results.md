# Scenario C: the behavioral test

The last policies of the ten schedules on seeds 4001–4040, 40 seeds each, with sampled actions, on 500 starts of each of three kinds built on test maps of generator seed 2: 600,000 episodes. Protocol digest `4776e629805df211`.

![The three decisions with every seed, and each outcome under all ten schedules](behavior_differences.png)

## The three decisions

Each is the first schedule minus the second, in percentage points, paired by seed, in the first 8 steps, with a two-sided Student-t interval at 98.33% so that the three share 95%. The margin is 5 points: a lower bound above +5 points supports the hypothesis; an upper bound below +5 points rules out an increase of that size; an interval that touches or crosses +5 points is inconclusive.

| Decision | Event, on its start set | Difference | First | Second | Mean difference and interval | Paired SD | First higher on | Verdict |
|---|---|---|---:|---:|---|---:|---:|---|
| H2 | The middle robot steps down from the standing tower in the first eight joint steps (tower starts) | Collector premium minus equal team | 77.9% | 1.6% | +76.3 (+70.6 to +82.0) | 14.5 | 40 of 40 | **supported** |
| H3, base | Two or more robots are refused the empty cell beneath the target, as a conflict, on at least two of the first eight joint steps (base starts) | Supporter premium minus equal team | 10.0% | 1.7% | +8.2 (+5.7 to +10.8) | 6.4 | 38 of 40 | **supported** |
| H3, middle | The two robots beside the base are refused the middle position, as a conflict, on at least two of the first eight joint steps (middle starts) | Supporter premium minus equal team | 81.9% | 4.1% | +77.9 (+74.6 to +81.1) | 8.3 | 40 of 40 | **supported** |

## H2's other readings

Outside the decisions: collector premium minus equal team, with unadjusted 95% intervals.

| Reading | Window | Mean difference and interval |
|---|---|---|
| The middle robot steps down, middle starts | first 8 steps | +20.2 (+17.5 to +23.0) |
| The middle robot steps down, middle starts | first 12 steps | +24.7 (+21.5 to +27.8) |
| The middle robot steps down, middle starts | first 16 steps | +27.3 (+23.9 to +30.6) |
| The middle robot steps down, middle starts | whole episode | +34.4 (+30.5 to +38.4) |
| The cell beneath the target is given up, base starts | first 8 steps | +58.0 (+54.2 to +61.7) |
| The cell beneath the target is given up, base starts | first 12 steps | +67.9 (+64.4 to +71.4) |
| The cell beneath the target is given up, base starts | first 16 steps | +71.9 (+68.6 to +75.2) |
| The cell beneath the target is given up, base starts | whole episode | +76.1 (+73.4 to +78.8) |

## H1: the third robot from a tower start

Exploratory, without a decision. Means over the seeds for the whole episode, a timeout charged the step limit, and each schedule minus equal team with an unadjusted 95% interval.

| Schedule | Steps to the pickup | Minus equal team | No pickup | Minus equal team | A climb at the standing tower refused | Minus equal team |
|---|---:|---|---:|---|---:|---|
| Equal team | 10.1 |  | 1.0% |  | 0.3% |  |
| Collector premium | 36.9 | +26.8 (+25.0 to +28.6) | 11.2% | +10.2 (+9.0 to +11.4) | 27.9% | +27.6 (+24.3 to +30.9) |
| Collector fixed 0.7 | 28.2 | +18.1 (+16.6 to +19.6) | 5.5% | +4.5 (+4.1 to +5.0) | 24.2% | +23.9 (+20.1 to +27.8) |
| Collector fixed 0.3 | 16.9 | +6.7 (+6.0 to +7.5) | 2.1% | +1.1 (+0.9 to +1.3) | 15.8% | +15.5 (+12.4 to +18.7) |
| Collector adaptive | 17.7 | +7.5 (+6.9 to +8.1) | 2.2% | +1.2 (+1.0 to +1.4) | 17.9% | +17.6 (+14.8 to +20.3) |
| Supporter premium | 10.9 | +0.8 (+0.6 to +0.9) | 1.7% | +0.7 (+0.6 to +0.9) | 0.4% | +0.1 (−0.1 to +0.3) |
| Supporter fixed 0.7 | 10.5 | +0.3 (+0.2 to +0.4) | 1.2% | +0.3 (+0.1 to +0.4) | 0.2% | −0.1 (−0.2 to −0.0) |
| Supporter fixed 0.3 | 10.3 | +0.2 (+0.1 to +0.2) | 1.1% | +0.1 (+0.1 to +0.2) | 0.2% | −0.1 (−0.3 to +0.0) |
| Supporter adaptive | 10.1 | −0.0 (−0.1 to +0.1) | 1.0% | −0.0 (−0.1 to +0.1) | 0.2% | −0.1 (−0.3 to +0.0) |
| Supporter adaptive, annealed | 10.1 | −0.0 (−0.1 to +0.1) | 0.9% | −0.0 (−0.2 to +0.1) | 0.3% | +0.0 (−0.1 to +0.2) |

## Tower starts

The walls and target of a map of the pool, with the reference plan's base and middle placed beneath the target and the third robot left on the ground where it was. 500 starts from 500 maps, digest `c48dc0c7f226349e`.

Means over the seeds, first 8 steps.

| Schedule | middle_left | top_refused |
|---|---:|---:|
| Equal team | 1.6% | 0.1% |
| Collector premium | 77.9% | 5.7% |
| Collector fixed 0.7 | 70.6% | 5.7% |
| Collector fixed 0.3 | 53.6% | 5.4% |
| Collector adaptive | 60.4% | 6.0% |
| Supporter premium | 0.1% | 0.2% |
| Supporter fixed 0.7 | 0.2% | 0.1% |
| Supporter fixed 0.3 | 0.4% | 0.1% |
| Supporter adaptive | 0.2% | 0.1% |
| Supporter adaptive, annealed | 1.7% | 0.2% |

Means over the seeds, whole episode.

| Schedule | middle_left | top_refused | no_pickup | steps |
|---|---:|---:|---:|---:|
| Equal team | 2.3% | 0.3% | 1.0% | 10.1 |
| Collector premium | 81.6% | 27.9% | 11.2% | 36.9 |
| Collector fixed 0.7 | 75.8% | 24.2% | 5.5% | 28.2 |
| Collector fixed 0.3 | 59.2% | 15.8% | 2.1% | 16.9 |
| Collector adaptive | 66.5% | 17.9% | 2.2% | 17.7 |
| Supporter premium | 0.3% | 0.4% | 1.7% | 10.9 |
| Supporter fixed 0.7 | 0.4% | 0.2% | 1.2% | 10.5 |
| Supporter fixed 0.3 | 0.7% | 0.2% | 1.1% | 10.3 |
| Supporter adaptive | 0.5% | 0.2% | 1.0% | 10.1 |
| Supporter adaptive, annealed | 2.4% | 0.3% | 0.9% | 10.1 |

## Middle starts

The same walls and target, with one robot beneath the target and the other two, drawn at random, next to it and facing it. 500 starts from 517 maps, digest `884061ab4e8418f8`.

Means over the seeds, first 8 steps.

| Schedule | middle_repeated | middle_simultaneous_twice | middle_left |
|---|---:|---:|---:|
| Equal team | 4.1% | 4.1% | 0.0% |
| Collector premium | 0.6% | 1.6% | 20.2% |
| Collector fixed 0.7 | 1.7% | 3.3% | 16.9% |
| Collector fixed 0.3 | 2.3% | 3.3% | 15.3% |
| Collector adaptive | 1.0% | 1.5% | 17.9% |
| Supporter premium | 81.9% | 82.0% | 0.0% |
| Supporter fixed 0.7 | 70.6% | 70.7% | 0.0% |
| Supporter fixed 0.3 | 54.5% | 54.6% | 0.0% |
| Supporter adaptive | 49.2% | 49.3% | 0.0% |
| Supporter adaptive, annealed | 4.1% | 4.1% | 0.0% |

Means over the seeds, whole episode.

| Schedule | middle_repeated | middle_simultaneous_twice | middle_left | no_pickup | steps |
|---|---:|---:|---:|---:|---:|
| Equal team | 4.1% | 4.1% | 0.0% | 0.0% | 2.3 |
| Collector premium | 0.7% | 1.9% | 34.4% | 5.6% | 24.3 |
| Collector fixed 0.7 | 1.8% | 3.6% | 27.9% | 2.1% | 17.3 |
| Collector fixed 0.3 | 2.4% | 3.4% | 19.8% | 0.1% | 8.8 |
| Collector adaptive | 1.1% | 1.5% | 22.3% | 0.1% | 8.8 |
| Supporter premium | 82.0% | 82.0% | 0.0% | 21.0% | 34.2 |
| Supporter fixed 0.7 | 70.6% | 70.7% | 0.0% | 7.2% | 19.6 |
| Supporter fixed 0.3 | 54.5% | 54.6% | 0.0% | 0.5% | 8.0 |
| Supporter adaptive | 49.2% | 49.3% | 0.0% | 0.6% | 8.0 |
| Supporter adaptive, annealed | 4.1% | 4.1% | 0.0% | 0.0% | 2.3 |

## Base starts

The same walls and target, with two robots drawn at random next to the empty cell beneath the target and facing it, and the third left where it was. 500 starts from 557 maps, digest `7565c643a0c627c2`.

Means over the seeds, first 8 steps.

| Schedule | base_repeated | base_left | middle_left |
|---|---:|---:|---:|
| Equal team | 1.7% | 0.1% | 0.6% |
| Collector premium | 12.0% | 58.1% | 22.7% |
| Collector fixed 0.7 | 12.0% | 54.8% | 24.2% |
| Collector fixed 0.3 | 6.7% | 35.8% | 21.5% |
| Collector adaptive | 5.0% | 37.5% | 25.2% |
| Supporter premium | 10.0% | 0.1% | 0.1% |
| Supporter fixed 0.7 | 7.1% | 0.0% | 0.1% |
| Supporter fixed 0.3 | 5.1% | 0.0% | 0.1% |
| Supporter adaptive | 5.6% | 0.1% | 0.1% |
| Supporter adaptive, annealed | 1.7% | 0.1% | 0.5% |

Means over the seeds, whole episode.

| Schedule | base_repeated | base_left | middle_left | no_pickup | steps |
|---|---:|---:|---:|---:|---:|
| Equal team | 1.8% | 0.1% | 0.9% | 0.1% | 8.4 |
| Collector premium | 14.9% | 76.2% | 46.5% | 9.7% | 37.3 |
| Collector fixed 0.7 | 13.6% | 70.2% | 44.1% | 4.6% | 29.0 |
| Collector fixed 0.3 | 7.2% | 46.0% | 33.5% | 0.9% | 16.5 |
| Collector adaptive | 5.3% | 48.4% | 39.5% | 0.9% | 16.9 |
| Supporter premium | 10.0% | 0.1% | 0.1% | 1.7% | 10.6 |
| Supporter fixed 0.7 | 7.1% | 0.1% | 0.2% | 0.7% | 9.4 |
| Supporter fixed 0.3 | 5.1% | 0.0% | 0.2% | 0.1% | 8.6 |
| Supporter adaptive | 5.6% | 0.1% | 0.2% | 0.1% | 8.7 |
| Supporter adaptive, annealed | 1.7% | 0.1% | 0.7% | 0.1% | 8.4 |

## The measures

- `middle_left`: a standing tower came apart: the middle robot stepped down.
- `base_left`: the cell beneath the target went from holding a ground robot to holding none.
- `base_repeated`: two or more robots were refused the empty cell beneath the target on two or more steps.
- `middle_repeated`: two robots were refused the middle position, as a conflict, on two or more steps.
- `middle_simultaneous_twice`: two robots climbed for the middle position at once on two or more steps, whatever reason the refusal gave.
- `top_refused`: a climb from the ground at a standing tower was refused.
- `no_pickup`: no pickup within the step limit (the whole episode, whatever the window).
- `steps`: joint steps to the pickup, a timeout charged the step limit (the whole episode).
