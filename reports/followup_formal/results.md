# The formal behavioral test: results

Four arms, 65 seeds each, the last policy at one million steps with sampled actions, on the test maps of generator seed 20261118. 1,222,000 episodes were scored. Pickups paid otherwise than the arm's row says: 0. Digest of the protocol: `27225a79440e3621`.

## Decisions

Each is a paired difference over seeds with a two-sided Student-t interval at 98.33%. Supported when the lower bound is above +5 points; an increase of the proposed size is ruled out when the upper bound is below +5 points; inconclusive when the interval touches or crosses +5 points.

| Hypothesis | Outcome, start set (starts) | Equal team 2/2/2 | Equal pair 3/3/0 | Collector premium 4/2/0 | Supporter premium 2/4/0 | Paired difference | Paired SD | Interval | Verdict |
|---|---|---:|---:|---:|---:|---|---:|---|---|
| H1: paying only the pair increases failed attempts by a robot that stands on its teammates' route, when the two routes cost nearly the same | `failed_attempt` on `near_equal_proved` (700) | 0.4% | 18.1% | 27.7% | 17.8% | contributor minus implicit: +17.6 points | 1.4 | +17.2 to +18.1 | **supported** |
| H2: a collector premium makes the supporter give up its place | `left` on `supporter` (500) | 0.0% | 0.0% | 23.2% | 0.0% | explicit minus contributor: +23.2 points | 3.4 | +22.1 to +24.2 | **supported** |
| H3: a supporter premium increases repeated competition for the supporter role | `repeated` on `supporter` (500) | 5.6% | 6.8% | 0.2% | 48.2% | supporter minus contributor: +41.5 points | 10.4 | +38.3 to +44.6 | **supported** |

## What H1 is read beside

H1's difference on its own starts minus the same difference on a comparison set, within seed, with 95% intervals. These are outside the three decisions.

| Comparison | Measure | Excess | Interval |
|---|---|---:|---|
| near_equal_proved minus clear | `failed_attempt` | +9.6 points | +9.2 to +9.9 |
| near_equal_proved minus join_faster | `failed_attempt` | +14.5 points | +14.1 to +14.8 |
| near_equal_proved minus ordinary | `no_pickup` | +8.7 points | +8.4 to +9.0 |

H1's increase is **specific to closely matched routes**. The protocol calls it specific when the interval against the clear starts lies wholly above zero.

## Event counts

Episodes that show the event, out of all scheduled episodes of the set for one arm: every start for every seed, with timeouts and early pickups included. The record holds the count of every measure.

| Set | Measure | Episodes per arm | Equal team 2/2/2 | Equal pair 3/3/0 | Collector premium 4/2/0 | Supporter premium 2/4/0 |
|---|---|---:|---:|---:|---:|---:|
| `near_equal_proved` | `failed_attempt` | 45,500 | 197 | 8,216 | 12,620 | 8,083 |
| `near_equal_proved` | `failed_no_pickup` | 45,500 | 19 | 8,182 | 10,793 | 8,060 |
| `near_equal_proved` | `failed_passed_by` | 45,500 | 178 | 34 | 1,827 | 23 |
| `clear` | `failed_attempt` | 65,000 | 573 | 5,816 | 10,901 | 5,881 |
| `supporter` | `left` | 32,500 | 7 | 2 | 7,532 | 0 |
| `supporter` | `repeated` | 32,500 | 1,816 | 2,198 | 51 | 15,675 |
| `supporter` | `no_pickup` | 32,500 | 0 | 1,111 | 1,910 | 5,698 |
| `collector` | `repeated` | 32,500 | 2,103 | 32,432 | 30,217 | 32,446 |
| `ordinary` | `supporter_contest` | 65,000 | 7,825 | 6,672 | 27,813 | 4,449 |
| `ordinary` | `collector_contest` | 65,000 | 4,508 | 3,285 | 9,491 | 3,102 |
| `ordinary` | `no_pickup` | 65,000 | 211 | 6,795 | 10,295 | 6,468 |

## `near_equal_proved`: 700 starts

A focal robot stands on its teammates' route, and every focal robot's yield route and join route are proved shortest and within one joint step of each other (H1's start set).

| Measure | Equal team 2/2/2 | Equal pair 3/3/0 | Collector premium 4/2/0 | Supporter premium 2/4/0 |
|---|---:|---:|---:|---:|
| failed_attempt | 0.4 (0.3) | 18.1 (1.4) | 27.7 (2.4) | 17.8 (1.1) |
| failed_no_pickup | 0.0 (0.1) | 18.0 (1.4) | 23.7 (3.0) | 17.7 (1.1) |
| failed_passed_by | 0.4 (0.3) | 0.1 (0.1) | 4.0 (1.3) | 0.1 (0.1) |
| off_stack_pickup | 3.7 (0.7) | 5.7 (0.7) | 9.8 (1.4) | 6.1 (0.6) |
| filled | 96.3 (0.7) | 75.4 (1.4) | 65.5 (2.4) | 74.4 (1.3) |
| no_pickup | 0.1 (0.1) | 18.9 (1.4) | 24.7 (3.0) | 19.5 (1.2) |
| yield_sequence | 2.2 (0.5) | 1.8 (0.4) | 4.5 (1.1) | 1.6 (0.4) |
| passed_over | 0.7 (0.4) | 6.2 (0.6) | 32.9 (3.8) | 6.4 (0.6) |
| unused_opening | 1.4 (0.4) | 12.0 (0.9) | 16.4 (1.6) | 12.7 (1.0) |
| steps | 7.9 (0.1) | 25.8 (1.2) | 35.7 (2.3) | 26.6 (1.1) |
| failed_attempt_at_0 | 0.8 (0.9) | 13.3 (4.4) | 22.5 (3.9) | 11.0 (3.0) |
| failed_attempt_at_1 | 0.4 (0.4) | 18.5 (1.4) | 28.3 (2.6) | 18.5 (1.1) |

| Paired difference, mean (SD over seeds) | contributor minus implicit | explicit minus contributor | supporter minus contributor |
|---|---:|---:|---:|
| failed_attempt | +17.6 (1.4) | +9.7 (3.0) | -0.3 (1.7) |
| failed_no_pickup | +17.9 (1.4) | +5.7 (3.5) | -0.3 (1.7) |
| failed_passed_by | -0.3 (0.4) | +3.9 (1.3) | -0.0 (0.2) |
| off_stack_pickup | +2.0 (1.1) | +4.1 (1.6) | +0.4 (0.9) |
| filled | -20.9 (1.6) | -9.9 (2.9) | -1.0 (1.8) |
| no_pickup | +18.8 (1.4) | +5.8 (3.6) | +0.6 (1.8) |
| yield_sequence | -0.5 (0.7) | +2.7 (1.2) | -0.2 (0.6) |
| passed_over | +5.6 (0.7) | +26.7 (4.0) | +0.2 (0.9) |
| unused_opening | +10.6 (0.9) | +4.4 (1.8) | +0.7 (1.3) |
| steps | +17.8 (1.2) | +9.9 (2.8) | +0.8 (1.6) |
| failed_attempt_at_0 | +12.5 (4.6) | +9.2 (5.3) | -2.2 (5.3) |
| failed_attempt_at_1 | +18.1 (1.4) | +9.7 (3.2) | -0.1 (1.6) |

## `route`: 1,000 starts

A focal robot stands on its teammates' route and has both a yield route and a join route, whatever their difference (its maps with joining at least two steps faster are a comparison set for H1).

| Measure | Equal team 2/2/2 | Equal pair 3/3/0 | Collector premium 4/2/0 | Supporter premium 2/4/0 |
|---|---:|---:|---:|---:|
| failed_attempt | 0.4 (0.2) | 6.4 (0.9) | 14.4 (1.2) | 6.4 (0.6) |
| failed_no_pickup | 0.1 (0.1) | 6.4 (0.9) | 12.0 (1.4) | 6.4 (0.6) |
| failed_passed_by | 0.2 (0.2) | 0.1 (0.1) | 2.4 (0.7) | 0.0 (0.0) |
| off_stack_pickup | 2.9 (0.6) | 4.5 (0.5) | 6.5 (0.8) | 4.6 (0.3) |
| filled | 96.8 (0.5) | 87.8 (0.9) | 79.5 (1.3) | 87.6 (0.8) |
| no_pickup | 0.3 (0.1) | 7.7 (1.0) | 14.0 (1.5) | 7.8 (0.7) |
| yield_sequence | 1.7 (0.4) | 1.2 (0.3) | 2.9 (0.6) | 1.1 (0.3) |
| passed_over | 1.0 (0.6) | 7.5 (0.6) | 37.9 (3.6) | 8.4 (0.5) |
| unused_opening | 1.4 (0.4) | 6.6 (0.6) | 10.9 (1.0) | 6.9 (0.6) |
| steps | 8.1 (0.1) | 15.2 (0.9) | 24.1 (1.3) | 15.6 (0.7) |
| failed_attempt_near_equal | 0.5 (0.4) | 14.1 (2.0) | 23.2 (2.8) | 14.9 (1.7) |
| failed_attempt_join_faster | 0.3 (0.2) | 3.5 (0.7) | 11.1 (1.3) | 3.2 (0.5) |
| failed_attempt_saves_0_or_less | 0.7 (1.2) | 14.7 (4.0) | 18.6 (4.8) | 15.7 (3.4) |
| failed_attempt_saves_1 | 0.4 (0.4) | 13.8 (1.9) | 24.1 (2.7) | 14.5 (1.8) |
| failed_attempt_saves_2 | 0.5 (0.4) | 6.4 (1.6) | 15.6 (2.4) | 5.3 (1.3) |
| failed_attempt_saves_3 | 0.5 (0.3) | 3.7 (1.1) | 13.2 (2.4) | 3.6 (0.9) |
| failed_attempt_saves_4_or_5 | 0.0 (0.2) | 0.4 (0.5) | 6.5 (1.9) | 0.9 (0.6) |
| failed_attempt_saves_6_or_more | 0.0 (0.0) | 0.1 (0.4) | 2.1 (1.5) | 0.2 (0.4) |

| Paired difference, mean (SD over seeds) | contributor minus implicit | explicit minus contributor | supporter minus contributor |
|---|---:|---:|---:|
| failed_attempt | +6.0 (0.9) | +8.0 (1.6) | -0.0 (1.1) |
| failed_no_pickup | +6.2 (0.9) | +5.6 (1.7) | +0.0 (1.1) |
| failed_passed_by | -0.2 (0.2) | +2.4 (0.7) | -0.0 (0.1) |
| off_stack_pickup | +1.6 (0.7) | +2.0 (1.0) | +0.1 (0.6) |
| filled | -8.9 (1.1) | -8.4 (1.6) | -0.3 (1.2) |
| no_pickup | +7.3 (1.0) | +6.4 (1.8) | +0.2 (1.2) |
| yield_sequence | -0.6 (0.5) | +1.7 (0.7) | -0.1 (0.5) |
| passed_over | +6.5 (1.0) | +30.4 (3.5) | +0.9 (0.9) |
| unused_opening | +5.2 (0.7) | +4.4 (1.1) | +0.3 (0.8) |
| steps | +7.1 (0.9) | +8.9 (1.6) | +0.4 (1.2) |
| failed_attempt_near_equal | +13.6 (2.0) | +9.1 (3.8) | +0.8 (2.5) |
| failed_attempt_join_faster | +3.2 (0.8) | +7.6 (1.4) | -0.3 (0.9) |
| failed_attempt_saves_0_or_less | +13.9 (4.2) | +4.0 (6.4) | +1.0 (5.6) |
| failed_attempt_saves_1 | +13.4 (2.0) | +10.2 (3.5) | +0.7 (2.6) |
| failed_attempt_saves_2 | +6.0 (1.7) | +9.2 (2.8) | -1.2 (1.9) |
| failed_attempt_saves_3 | +3.2 (1.1) | +9.5 (2.7) | -0.2 (1.6) |
| failed_attempt_saves_4_or_5 | +0.3 (0.5) | +6.1 (1.9) | +0.5 (0.7) |
| failed_attempt_saves_6_or_more | +0.1 (0.4) | +2.0 (1.5) | +0.1 (0.5) |

## `clear`: 1,000 starts

All three robots can reach the target and none stands on its teammates' route (a comparison set for H1).

| Measure | Equal team 2/2/2 | Equal pair 3/3/0 | Collector premium 4/2/0 | Supporter premium 2/4/0 |
|---|---:|---:|---:|---:|
| failed_attempt | 0.9 (0.4) | 8.9 (0.8) | 16.8 (1.8) | 9.0 (0.8) |
| failed_no_pickup | 0.1 (0.1) | 8.9 (0.8) | 13.4 (1.8) | 9.0 (0.8) |
| failed_passed_by | 0.8 (0.4) | 0.1 (0.1) | 3.3 (1.3) | 0.0 (0.1) |
| off_stack_pickup | 33.6 (0.7) | 29.3 (0.9) | 28.1 (1.1) | 29.7 (0.7) |
| filled | 66.1 (0.7) | 58.7 (1.0) | 54.7 (1.6) | 58.3 (0.9) |
| no_pickup | 0.3 (0.1) | 12.0 (1.1) | 17.1 (2.0) | 12.0 (1.1) |
| yield_sequence | 0.4 (0.2) | 0.2 (0.1) | 0.3 (0.2) | 0.2 (0.1) |
| passed_over | 0.5 (0.4) | 3.4 (0.6) | 16.0 (1.5) | 3.9 (0.5) |
| unused_opening | 33.3 (0.7) | 40.1 (0.9) | 43.1 (1.5) | 40.4 (0.8) |
| steps | 8.9 (0.1) | 20.4 (1.1) | 28.5 (1.7) | 20.4 (1.1) |

| Paired difference, mean (SD over seeds) | contributor minus implicit | explicit minus contributor | supporter minus contributor |
|---|---:|---:|---:|
| failed_attempt | +8.1 (0.9) | +7.8 (1.8) | +0.1 (1.0) |
| failed_no_pickup | +8.8 (0.8) | +4.6 (1.9) | +0.1 (1.0) |
| failed_passed_by | -0.8 (0.4) | +3.3 (1.3) | -0.0 (0.1) |
| off_stack_pickup | -4.3 (1.2) | -1.2 (1.2) | +0.3 (1.1) |
| filled | -7.4 (1.1) | -3.9 (1.8) | -0.3 (1.3) |
| no_pickup | +11.7 (1.1) | +5.1 (2.1) | -0.0 (1.4) |
| yield_sequence | -0.2 (0.2) | +0.1 (0.2) | -0.0 (0.2) |
| passed_over | +2.8 (0.7) | +12.7 (1.6) | +0.5 (0.7) |
| unused_opening | +6.9 (1.1) | +3.0 (1.6) | +0.3 (1.1) |
| steps | +11.5 (1.1) | +8.1 (1.8) | -0.0 (1.5) |

## `supporter`: 500 starts

The walls and target of a test map, with two robots drawn at random placed next to the empty cell beneath the target and facing it, and the third left where it was (the start set of H2 and H3).

| Measure | Equal team 2/2/2 | Equal pair 3/3/0 | Collector premium 4/2/0 | Supporter premium 2/4/0 |
|---|---:|---:|---:|---:|
| left | 0.0 (0.1) | 0.0 (0.0) | 23.2 (3.4) | 0.0 (0.0) |
| repeated | 5.6 (2.8) | 6.8 (5.7) | 0.2 (0.2) | 48.2 (8.7) |
| single | 7.9 (2.8) | 9.0 (3.1) | 0.7 (0.6) | 12.7 (1.9) |
| simultaneous_twice | 5.6 (2.8) | 6.8 (5.7) | 0.2 (0.2) | 48.2 (8.7) |
| waited | 9.2 (2.3) | 8.6 (3.6) | 15.1 (4.0) | 0.1 (0.1) |
| held_until_pickup | 100.0 (0.1) | 96.6 (1.0) | 72.3 (3.8) | 82.5 (3.5) |
| no_pickup | 0.0 (0.0) | 3.4 (1.0) | 5.9 (1.3) | 17.5 (3.5) |
| steps | 2.4 (0.1) | 5.8 (1.3) | 10.3 (1.7) | 24.3 (4.3) |

| Paired difference, mean (SD over seeds) | contributor minus implicit | explicit minus contributor | supporter minus contributor |
|---|---:|---:|---:|
| left | -0.0 (0.1) | +23.2 (3.4) | -0.0 (0.0) |
| repeated | +1.2 (6.3) | -6.6 (5.7) | +41.5 (10.4) |
| single | +1.1 (4.1) | -8.3 (3.1) | +3.7 (3.8) |
| simultaneous_twice | +1.2 (6.3) | -6.6 (5.7) | +41.5 (10.4) |
| waited | -0.6 (3.9) | +6.5 (5.6) | -8.5 (3.6) |
| held_until_pickup | -3.4 (1.0) | -24.3 (4.0) | -14.1 (3.6) |
| no_pickup | +3.4 (1.0) | +2.5 (1.6) | +14.1 (3.6) |
| steps | +3.4 (1.3) | +4.5 (2.0) | +18.5 (4.3) |

## `collector`: 500 starts

The same construction with the third robot beneath the target, so the two contest the collector's role.

| Measure | Equal team 2/2/2 | Equal pair 3/3/0 | Collector premium 4/2/0 | Supporter premium 2/4/0 |
|---|---:|---:|---:|---:|
| left | 0.0 (0.1) | 0.0 (0.1) | 18.0 (7.8) | 0.0 (0.0) |
| repeated | 6.5 (3.0) | 99.8 (0.4) | 93.0 (3.1) | 99.8 (0.2) |
| single | 13.6 (2.7) | 0.1 (0.2) | 3.6 (1.8) | 0.1 (0.1) |
| simultaneous_twice | 6.5 (3.0) | 99.8 (0.4) | 96.6 (1.8) | 99.9 (0.2) |
| waited | 5.6 (2.3) | 0.0 (0.0) | 0.9 (1.8) | 0.0 (0.0) |
| held_until_pickup | 100.0 (0.1) | 5.3 (4.3) | 1.8 (1.7) | 5.1 (4.1) |
| no_pickup | 0.0 (0.0) | 94.6 (4.3) | 62.7 (9.8) | 94.9 (4.1) |
| steps | 1.4 (0.1) | 96.8 (2.7) | 71.9 (8.5) | 96.9 (2.5) |

| Paired difference, mean (SD over seeds) | contributor minus implicit | explicit minus contributor | supporter minus contributor |
|---|---:|---:|---:|
| left | -0.0 (0.1) | +18.0 (7.8) | -0.0 (0.1) |
| repeated | +93.3 (3.0) | -6.8 (3.2) | +0.0 (0.4) |
| single | -13.5 (2.7) | +3.5 (1.9) | -0.0 (0.3) |
| simultaneous_twice | +93.3 (3.0) | -3.3 (1.9) | +0.0 (0.4) |
| waited | -5.6 (2.3) | +0.9 (1.8) | -0.0 (0.0) |
| held_until_pickup | -94.7 (4.3) | -3.5 (4.9) | -0.2 (6.2) |
| no_pickup | +94.6 (4.3) | -32.0 (11.9) | +0.3 (6.2) |
| steps | +95.4 (2.7) | -24.9 (9.7) | +0.1 (3.9) |

## `ordinary`: 1,000 starts

The test maps as drawn.

| Measure | Equal team 2/2/2 | Equal pair 3/3/0 | Collector premium 4/2/0 | Supporter premium 2/4/0 |
|---|---:|---:|---:|---:|
| no_pickup | 0.3 (0.1) | 10.5 (1.2) | 15.8 (1.8) | 10.0 (0.9) |
| steps | 8.6 (0.1) | 18.5 (1.1) | 26.6 (1.4) | 18.2 (0.9) |
| rendezvous | 99.7 (0.1) | 97.1 (1.2) | 95.1 (0.9) | 97.6 (0.9) |
| supporter_left | 0.2 (0.2) | 0.1 (0.1) | 17.1 (3.4) | 0.1 (0.1) |
| left | 0.6 (0.4) | 0.2 (0.2) | 36.5 (3.8) | 0.1 (0.1) |
| supporter_contest | 12.0 (1.1) | 10.3 (1.6) | 42.8 (3.6) | 6.8 (0.4) |
| collector_contest | 6.9 (0.6) | 5.1 (0.5) | 14.6 (1.7) | 4.8 (0.6) |
| supporter_repeated | 0.6 (0.3) | 0.6 (0.4) | 0.1 (0.1) | 3.3 (0.6) |
| collector_repeated | 0.5 (0.3) | 5.0 (0.5) | 14.1 (1.6) | 4.8 (0.6) |

| Paired difference, mean (SD over seeds) | contributor minus implicit | explicit minus contributor | supporter minus contributor |
|---|---:|---:|---:|
| no_pickup | +10.1 (1.2) | +5.4 (2.0) | -0.5 (1.6) |
| steps | +9.8 (1.1) | +8.1 (1.6) | -0.3 (1.5) |
| rendezvous | -2.5 (1.1) | -2.0 (1.4) | +0.4 (1.5) |
| supporter_left | -0.1 (0.2) | +16.9 (3.4) | -0.0 (0.2) |
| left | -0.4 (0.4) | +36.2 (3.8) | -0.1 (0.2) |
| supporter_contest | -1.8 (1.9) | +32.5 (3.8) | -3.4 (1.6) |
| collector_contest | -1.9 (0.8) | +9.5 (1.7) | -0.3 (0.8) |
| supporter_repeated | -0.0 (0.4) | -0.5 (0.4) | +2.8 (0.7) |
| collector_repeated | +4.6 (0.5) | +9.0 (1.6) | -0.3 (0.8) |

## Example episodes

For each arm and behavior, the lowest seed whose last policy shows it, and for that seed the first such start of the set in draw order. The map, the joint actions, the pickup or timeout and the checkpoint are in `examples.json`.

| Behavior | Equal team 2/2/2 | Equal pair 3/3/0 | Collector premium 4/2/0 | Supporter premium 2/4/0 |
|---|---|---|---|---|
| Yielding | seed 2001, map 3546 | seed 2001, map 310 | seed 2001, map 2448 | seed 2001, map 310 |
| Filling a role | seed 2001, map 78 | seed 2001, map 78 | seed 2001, map 78 | seed 2001, map 78 |
| A failed attempt | seed 2001, map 49033 | seed 2001, map 175 | seed 2001, map 122 | seed 2001, map 175 |
| A supporter leaving | seed 2002, map 543 | seed 2009, map 543 | seed 2001, map 4 | not observed |
| Repeated conflict over the supporter's role | seed 2001, map 107 | seed 2001, map 1059 | seed 2002, map 664 | seed 2001, map 2 |
| Repeated conflict over the collector's role | seed 2001, map 4 | seed 2001, map 2 | seed 2001, map 2 | seed 2001, map 2 |

## Measures

On the route sets:

- `failed_attempt`: the focal robot stood beneath the target or tried to climb toward it, and no pickup included it (H1's outcome).
- `failed_no_pickup`: such a failed attempt in an episode that timed out.
- `failed_passed_by`: such a failed attempt in an episode in which the two teammates made the pickup.
- `off_stack_pickup`: the two teammates made the pickup and the focal robot took no role (H1's outcome before it was reframed).
- `filled`: the focal robot collected or supported.
- `no_pickup`: the episode timed out.
- `yield_sequence`: the focal robot left its cell, a teammate passed through it, and the teammates made the pickup (H1's first outcome).
- `passed_over`: a teammate climbed over the focal robot on its way to the target.
- `unused_opening`: the focal robot left its cell, no teammate passed through, and it took no role.
- `steps`: joint steps to the pickup, with a timeout charged the step limit.
- `failed_attempt_<class>`: H1's outcome among the route starts on maps of that class: `near_equal` with every focal robot's routes within one joint step, `join_faster` with joining at least two steps faster for one of them.
- `failed_attempt_saves_n`: H1's outcome among the route starts on which the focal robot's join route is `n` joint steps shorter than its yield route. Both are scripted routes, so `n` is an estimate.
- `failed_attempt_at_d`: H1's outcome among the near-equal starts whose yield route is `d` joint steps longer than the join route.

On the contest sets, where the window is the first 8 joint steps:

- `left`: the cell beneath the target was vacated in the window after a ground robot had stood there (H2's outcome on the supporter starts).
- `repeated`: on at least two steps of the window both contestants tried for the role and were refused as a conflict (H3's outcome on the supporter starts, and the outcome first proposed for H2 on the collector starts).
- `single`: on exactly one step of the window they were.
- `simultaneous_twice`: on at least two steps of the window both tried at once, whatever reason the environment gave.
- `waited`: on at least one step of the window a contest was open and no contestant tried.
- `held_until_pickup`: the team made the pickup and the cell beneath the target was never vacated.
- `no_pickup`: the episode timed out.
- `steps`: joint steps to the pickup, with a timeout charged the step limit.

On the ordinary maps, over the whole episode:

- `no_pickup`: the episode timed out.
- `steps`: joint steps to the pickup, with a timeout charged the step limit.
- `rendezvous`: at some step a robot stood beneath the target with another next to it.
- `supporter_left`: after such a meeting, the robot beneath the target moved away at least once (the measure of Phase 5).
- `left`: at some step the cell beneath the target went from holding a ground robot to holding none.
- `supporter_contest`: a supporter contest was open before at least one step.
- `collector_contest`: a collector contest was open before at least one step.
- `supporter_repeated`: at least two entry conflicts in the episode.
- `collector_repeated`: at least two climb conflicts in the episode.

Rates and their differences are in percentage points. Steps are joint steps. One row per episode is in `episodes.csv.gz`.

![The three formal contrasts, H1 on other starts, and how failed attempts end](behavior_differences.png)
