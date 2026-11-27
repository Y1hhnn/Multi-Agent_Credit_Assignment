# Method

## A controlled credit-assignment comparison

The environment is a custom discrete 3D gridworld implemented in Python. Robots act synchronously using six actions: forward, turn left, turn right, climb, descend, and stay. Pickup events identify the collector and its support chain. The allocator reads those events and distributes a fixed team reward of six; other steps pay zero. Stacking itself earns no reward.

| Rule | B: collector / supporter / off-stack | C: top / middle / base |
|---|---|---|
| Equal team | 2 / 2 / 2 | 2 / 2 / 2 |
| Equal participants | 3 / 3 / 0 | 2 / 2 / 2 |
| Collector bonus | 4 / 2 / 0 | 3 / 1.5 / 1.5 |
| Supporter bonus | 2 / 4 / 0 | 1 / 2.5 / 2.5 |

C uses `collector_premium` and `supporter_premium`, which move one reward unit between the collector and its support chain. The older `explicit` rule would pay 4 / 1 / 1 in C and is not the C collector-bonus arm reported here.

For adaptive credit, $r_i=\lambda r_i^{\mathrm{role}}+(1-\lambda)r_i^{\mathrm{equal}}$. Every block of 100 completed training episodes sets the next block's weight to $\lambda=0.7-0.4s$, where $s$ is the block's pickup rate. An episode keeps the weight it had when it started. Validation outcomes do not update this controller.

The annealed rule multiplies that adaptive weight by a factor that stays at one through 120,000 environment steps, decreases linearly to zero at 240,000, and stays at zero afterwards. This schedule uses training steps, not episodes.

## Multi-agent PPO

All robots share an actor with two 128-unit tanh hidden layers. Each actor receives an observation in its own frame: a local 5 × 5 window, target offset, own height/support status, and relative teammate features. It does not receive a robot ID or absolute location. A centralized critic receives the focal robot's observation plus the full team state and wall map.

Training uses clipped PPO with generalized advantage estimation. Rollouts keep time, environment, and robot dimensions distinct. True terminal pickups bootstrap to zero; time-limit truncations bootstrap from the final state's value. Checkpoints preserve model, optimizer, environments, reward-controller state, and random-number state so an interrupted run can resume.

See [the PPO implementation](warehouse/ppo.py), [observations](warehouse/obs.py), and [training loop](warehouse/train.py).

## Evaluation and interpretation

Maps are assigned to training, validation, and test splits using canonical layout keys that account for rotation, reflection, and robot order. Experiments compare training seeds in pairs. Evaluation samples each robot's actions from reproducible streams and does not feed outcomes back into training.

The front-page table and portfolio performance figure use the **last policy at 1M steps**. The original B ten-arm report also contains a separate outcome named `final_success`, which evaluates a checkpoint selected using validation results. For B's last-policy rates, read `arms.<arm>.last_success.mean`. For C, read `arms.<arm>.mean.last_success`. These two checkpoint definitions must not be mixed.

Early AUC is normalized validation-success area through 240,000 training steps. B and C use different tasks and curricula; compare reward rules within each scenario rather than interpreting their absolute AUC difference as a controlled task comparison. A is a three-seed development check; B and C are larger comparisons. Controlled behavioral starts measure specific choices and do not estimate their frequency on arbitrary deployment trajectories.

The observations concern simulated stacking tasks with sparse rewards. They do not establish that equal sharing is always optimal in other multi-agent settings.
