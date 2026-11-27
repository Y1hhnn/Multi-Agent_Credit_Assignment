# Running the compact repository

Install Python 3.10 and the dependencies using the [quick start](README.md#quick-start). The core training and evaluation entry points run on CPU without the research archive, PettingZoo, or Gymnasium.

## Train and evaluate

A single B run using equal sharing:

```bash
python -m warehouse.train --task B --method implicit --seed 1001 --steps 1000000 --num-envs 16 --rollout-steps 125 --eval-interval 20000 --eval-maps 100 --out runs/B/implicit/seed1001
python -m warehouse.evaluate --run runs/B/implicit/seed1001 --split validation --maps 100
```

Use `--method explicit`, `adaptive`, `supporter`, `supporter_adaptive`, or `supporter_annealed` to compare the corresponding B rules. For a fixed blend, use `--method fixed --fixed-weight 0.3` or `--method supporter_fixed --fixed-weight 0.3`.

A C run uses the recorded three-stage curriculum:

```bash
python -m warehouse.train --task C --method implicit --seed 4001 --steps 1000000 --num-envs 16 --rollout-steps 125 --eval-interval 20000 --eval-maps 100 --curriculum '[[0,2,2],[100000,2,0],[400000,null,0]]' --out runs/C/implicit/seed4001
python -m warehouse.evaluate --run runs/C/implicit/seed4001 --split validation --maps 100
```

C's collector variants are `collector_premium`, `collector_premium_fixed`, and `collector_premium_adaptive`. Supporter variants use `supporter_premium`, `supporter_premium_fixed`, `supporter_premium_adaptive`, and `supporter_premium_annealed`.

A curriculum stage is `[first_step, spawn_radius, robots_prebuilt]`. Validation starts every robot on the ground even when training starts with part of the tower in place.

Resume an interrupted run with its saved configuration:

```bash
python -m warehouse.train --out runs/B/implicit/seed1001 --resume
```

Each run writes `config.json`, `metrics.jsonl`, `summary.json`, resumable `checkpoint.pt`, and saved policies under `policies/`. The `runs/` directory is ignored by Git. The generic evaluation command demonstrates evaluation on a fresh validation sample; it does not recreate the full study's paired test analysis.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The retained suite covers synchronous motion, support and pickup events, reward conservation, map splits, observations, PPO updates, curriculum, deterministic evaluation, and checkpoint resume. Research orchestration and media-rendering tests remain in the archive.

Snapshot validation on 2026-11-27: 321 tests passed on Python 3.10.16 with the pinned dependencies. All local Markdown links resolved and all 67 copied source files matched their recorded SHA-256 checksums.

## Recorded results

[RESULTS.md](RESULTS.md) links the saved tables, JSON summaries, figures, and selected videos. These files can be read without training. No pretrained weights are included. Per-run paths and protocol digests inside the original JSON records refer to the source experiment archive.

This repository supports new individual training runs. To reconstruct every formal study, locked behavioral start set, figure, and video, use the [full experiment instructions](https://github.com/Y1hhnn/Multi-Agent_Warehouse/blob/f788c2cee43d073d849441aea5ba8d01ec7cc7ef/REPRODUCING.md) and the corresponding source revision in [SOURCE.json](SOURCE.json). The compact snapshot omits batch launchers, full episode records, training logs, and rendering dependencies; its retained summaries are not a replacement for those inputs. Exact equality on another machine is not guaranteed.
