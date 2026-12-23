# Meta-Federated Reinforcement Learning for Adaptive Traffic Signal Control

Code for the method behind Indian patent application No. 202641082856 (published), *Traffic Management System and Method for Adaptive Traffic Signal Control*.

## What it does

Four traffic lights in a [SUMO](https://eclipse.dev/sumo/) road network each run their own Q-learning agent. In every training round:

1. **Local learning:** each agent learns from its own junction for a few epochs.
2. **Federated averaging:** the agents' Q-tables are averaged into one shared table, so junctions learn from each other without sharing raw traffic data.
3. **Meta-adaptation:** each agent briefly adapts the shared table back to its own junction, then saves it.

Rewards and traffic metrics (waiting time, queue length, average speed and mean travel time) are logged every round.

## Files

| File | What it is |
|---|---|
| `checkm.py` | Training loop: the agents, federated averaging, meta-adaptation and the reward plot |
| `sumo_env.py` | Gymnasium environment around SUMO (via TraCI): observations, rewards and metrics for each junction |
| `sumo_traci.py` | Small TraCI script that runs the network with a placeholder controller |
| `QTable/` | Saved Q-tables (one per junction) and SUMO metrics for four training setups: `RL`, `RL sche`, `afl` and `mfl` |
| `QTable/train_graph/` | Training curves for each setup |

## How to run it

1. Install [SUMO](https://eclipse.dev/sumo/) and set `SUMO_HOME`.
2. Install the Python packages: `pip install traci sumolib gymnasium numpy pandas matplotlib`
3. Put your SUMO network and route files in a `maps/` folder as `network2.net.xml` and `routes2.rou.xml` (they are not included here).
4. Run `python checkm.py`

Default settings: 4 agents, 3 global rounds, 2 local epochs, 1,000 steps per epoch and 10 meta-adaptation steps.

## Author

Siya Bansal, VIT Chennai
