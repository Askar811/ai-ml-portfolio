# PPO Robot Navigation

A Proximal Policy Optimization (PPO) agent, written directly in PyTorch without an RL library, that learns to move around obstacles to a random goal on a 7x7 grid.

## Results

Greedy policy over 300 evaluation episodes, compared with uniformly random moves:

| Run | Success | Mean steps | Mean collisions |
|---|---:|---:|---:|
| Random moves | 23.7% | 29.82 | 8.90 |
| PPO, 15,000 steps, seed 42 | 25.3% | 27.31 | 4.24 |
| PPO, 100,000 steps, seed 42 | 98.0% | 5.56 | 0.00 |
| PPO, 100,000 steps, seed 1 | 97.7% | 5.62 | 0.12 |
| PPO, 100,000 steps, seed 7 | 98.7% | 5.37 | 0.12 |

At 15,000 steps the agent mostly learned to avoid collisions and barely beat random moves on success. The same code trained for 100,000 steps solves almost every episode, so the first run was undertrained rather than wrong.

![Learning curve at 100,000 steps](results_100k/learning_curve.png)

## Run it

```bash
pip install -r requirements.txt
python ppo_robot.py --steps 100000 --seed 42 --out results
```

## How it works

- **Observation (10 values):** agent position, goal position, relative distance to the goal, and whether each of the four neighbouring cells is blocked.
- **Actions:** up, down, left, right.
- **Reward:** -0.04 per step, +0.12 per cell closer to the goal, -0.20 per collision, +3 for reaching the goal. Episodes stop after 35 steps.
- **Model:** actor-critic network with two 64-unit tanh layers.
- **Training:** clipped objective (0.2), discount 0.99, GAE lambda 0.95, 5 epochs per 1,024-step rollout, minibatch 256, Adam at 3e-4, gradient clipping at 0.5.

## Limitations

- The grid and its obstacles are fixed, so this does not show that the agent handles new layouts.
- This is a simple grid simulation, not a physical robot or a physics simulator.
- PPO and random runs share an evaluation seed, but their start and goal positions can differ.
- Next steps: test unseen obstacle layouts and compare with a shortest-path (BFS) baseline.

## Files

- `ppo_robot.py`: environment, model, training and evaluation
- `results_15k/`, `results_100k/`: metrics, plots and episode data (trained weights are in `results_100k/`)

Developed with the help of AI coding assistants.
