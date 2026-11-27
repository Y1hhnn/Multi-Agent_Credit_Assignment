# Results

## Overall performance and learning

The [front-page table](README.md#main-results) compares the last policy after 1M steps. The figure below adds the full set of reward strategies. Each B/C point is a mean over 40 training seeds; B uses 500 test maps and C uses 1,000.

![Early AUC and final-policy test pickup rates](reports/videos/studies/overall-performance.svg)

![Mean validation pickup rates over training](reports/videos/studies/learning-curves.svg)

The learning curves show 40-seed means on 100 validation maps at 20k-step intervals. Rows separate collector and supporter bonuses; equal sharing is repeated for comparison. The shaded interval is the first 240k steps used for early AUC. C changes its training-start curriculum at 100k and 400k steps; validation always begins on the ground.

| Study | Tables | Source data |
|---|---|---|
| A: two-robot development check | [Results](reports/phase3/results.md) | [Summary](reports/phase3/summary.json) |
| B: ten reward rules | [Results](reports/followup_performance/results.md) | [Summary](reports/followup_performance/summary.json) |
| C: ten reward schedules | [Results](reports/scenario_c/results.md) | [Summary](reports/scenario_c/summary.json) · [Protocol](reports/scenario_c/protocol.json) |

The B report's `final_success` outcome uses a checkpoint selected on validation data. Its separate `last_success` outcome supplies the front-page values. The figure and front-page table therefore do not use every column labelled “final success” interchangeably.

## Why role bonuses change behavior

In B, the formal follow-up used 65 fresh training seeds per rule and scored 1,222,000 episodes on controlled starts. The three prespecified comparisons used paired 98.33% intervals and a five-percentage-point margin.

| Hypothesis | Contrast | Mean change | 98.33% interval |
|---|---|---:|---:|
| Paying only participants increases the third robot's failed attempts | Equal pair minus equal team | +17.6 pp | +17.2 to +18.1 pp |
| A collector bonus makes the supporter leave | Collector bonus minus equal pair | +23.2 pp | +22.1 to +24.2 pp |
| A supporter bonus increases repeated support-role conflict | Supporter bonus minus equal pair | +41.5 pp | +38.3 to +44.6 pp |

[Full B behavior results](reports/followup_formal/results.md) · [Recorded data](reports/followup_formal/summary.json)

C tested 40 seeds per schedule on 500 tower, 500 middle, and 500 base starts (600,000 episodes). The collector bonus increased middle-robot departures from an existing tower by 76.3 pp relative to equal sharing. The supporter bonus increased repeated base conflict by 8.2 pp and middle-position conflict by 77.9 pp. All three passed the prespecified five-point margin.

[Full C behavior results and intervals](reports/scenario_c/behavior_results.md) · [Recorded data](reports/scenario_c/behavior_summary.json)

## When to remove the bonus

![Adaptive supporter weight followed by a gradual return to equal sharing](reports/videos/studies/supporter-bonus-schedule.svg)

In B's independent 40-seed, three-arm experiment, annealing improved early AUC over equal sharing by 0.063 (98.33% interval 0.035–0.090). Final-policy success was 99.75%, compared with 99.73% for equal sharing and 98.83% for continuing the adaptive supporter bonus. The final rate was preserved under the prespecified 0.5-point noninferiority margin.

In C, the same schedule reduced early AUC relative to equal sharing by 0.035 (99.44% interval −0.053 to −0.017). Final-policy success remained within the preservation margin. The acceleration found in B did not transfer to C.

![The reward schedule has different effects in B and C](reports/videos/studies/schedule-transfer.svg)

[B schedule experiment](reports/followup_annealing/results.md) · [B data](reports/followup_annealing/summary.json) · [C comparison](reports/scenario_c/results.md)

## Selected replays

Each clip illustrates an episode or behavior; aggregate evidence comes from the studies above.

| Clip | Purpose |
|---|---|
| [Three cooperation tasks](reports/videos/studies/task-comparison.mp4) | A, B, and C pickups from ground starts |
| [Third-robot participation](reports/videos/studies/third-robot.mp4) | Reward eligibility and failed participation in B |
| [Support stability](reports/videos/studies/supporter-leaves.mp4) | A supporter leaves its position in B |
| [Competition for support](reports/videos/studies/supporters-compete.mp4) | Repeated conflict over a support position in B |
| [Tower support](reports/videos/studies/tower-support.mp4) | Middle support in C |
| [B comparison](reports/videos/studies/scenario-b-full-comparison.mp4) | Supplementary side-by-side policies |
| [C comparison](reports/videos/studies/scenario-c-full-comparison.mp4) | Supplementary side-by-side policies |

See [METHOD.md](METHOD.md#evaluation-and-interpretation) for evaluation definitions and limitations, and [REPRODUCING.md](REPRODUCING.md) for what can be rerun from this compact snapshot.
