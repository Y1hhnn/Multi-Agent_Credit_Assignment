# Credit Assignment for Multi-Agent Warehouse Tasks

When a successful pickup depends on several robots, who should receive the credit? This project compares **explicit, implicit, and adaptive credit assignment** in a custom 3D gridworld, using multi-agent PPO to study role coordination, learning speed, and pickup success.

**Yihan Zhao** · Python · NumPy · PyTorch

![Three cooperative warehouse tasks and their reward rules](reports/videos/studies/cooperative-pickup.webp)

[Results and replays](RESULTS.md) · [Method](METHOD.md) · [Running the code](REPRODUCING.md)

## The task

| Scenario | Team | Required cooperation |
|---|---|---|
| A | Two robots | One supports the other to reach a parcel. |
| B | Three robots | Any two can collect; one robot can remain off the stack. |
| C | Three robots | All three must form a tower. |

Every target pickup pays six reward units. Explicit rules assign credit by the roles recorded at pickup; implicit credit divides it equally across the team. Adaptive rules blend a role bonus with equal sharing according to recent training success. The experiments also compare supporter bonuses, fixed mixtures, and a schedule that gradually removes the bonus.

## Main results

Mean pickup rates for the **last policy after one million joint environment steps**, evaluated with sampled actions. Explicit and adaptive below use the collector-bonus variants.

| Scenario | Explicit | Implicit | Adaptive | Evaluation |
|---|---:|---:|---:|---|
| A | 85.7% | **99.7%** | — | 3 development seeds; 200 held-out validation maps |
| B | 83.5% | **99.6%** | 98.2% | 40 seeds; 500 test maps |
| C | 84.1% | **99.3%** | 97.2% | 40 seeds; 1,000 test maps |

Equal sharing had the highest mean final pickup rate in each ten-strategy B/C comparison. Behavioral follow-ups found that paying only the participating pair increased failed attempts by the third robot, collector bonuses destabilized support, and supporter bonuses increased competition for support positions.

An early supporter bonus followed by equal sharing accelerated learning in B while preserving final performance. The same schedule slowed early learning in C. Reward timing therefore depended on the cooperation the task required.

![Early learning and final test success across reward strategies](reports/videos/studies/overall-performance.svg)

[See learning curves, behavior comparisons, uncertainty, and evaluation details](RESULTS.md).

## Quick start

Run from this repository's root with Python 3.10:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m warehouse.train --task A --method implicit --seed 0 --steps 200000 --eval-interval 20000 --out runs/demo
python -m warehouse.evaluate --run runs/demo --split validation --maps 100
```

On Windows, activate with `.venv\Scripts\activate`. This short run demonstrates training and evaluation; the table above comes from the larger recorded experiments.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Code guide

| File | Purpose |
|---|---|
| [warehouse/core.py](warehouse/core.py) | Synchronous gridworld dynamics, stacking, pickups, and event records |
| [warehouse/credit.py](warehouse/credit.py) | Equal, role-based, adaptive, and annealed reward allocation |
| [warehouse/ppo.py](warehouse/ppo.py) | Shared actor, centralized critic, GAE, and clipped PPO updates |
| [warehouse/train.py](warehouse/train.py) | Rollouts, curriculum, validation, checkpointing, and exact resume |
| [warehouse/evaluate.py](warehouse/evaluate.py) | Evaluation on held-out maps with reproducible action sampling |
| [warehouse/maps.py](warehouse/maps.py) · [obs.py](warehouse/obs.py) | Map splits and robot-relative observations |
| [warehouse/analysis.py](warehouse/analysis.py) · [opportunity.py](warehouse/opportunity.py) | Behavioral measurements and controlled starts |
| [tests](tests) | Core environment, reward, PPO, and training checks |

This compact repository contains the runnable core and selected research results. The [research archive](https://github.com/Y1hhnn/Multi-Agent_Warehouse) retains the full experiment orchestration, legacy implementation, and research history. Model checkpoints are not bundled here; the archive documents how to regenerate them. [SOURCE.json](SOURCE.json) records the source revision and copied-file checksums.

[MIT License](LICENSE)
