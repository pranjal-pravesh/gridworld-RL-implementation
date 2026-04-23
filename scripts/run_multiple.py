"""Multiple training runs — averaged metrics for the report."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.env.gridworld import GridWorldEnv
from src.algorithms.q_learning  import QLearningAgent
from src.algorithms.sarsa        import SARSAAgent
from src.algorithms.entropy_rl   import EntropyRLAgent
from src.training.runner         import run_multiple
from src.utils.plotting          import plot_results

N_RUNS     = 10
N_EPISODES = 1500

env    = GridWorldEnv()
agents = {
    'Q-Learning':  QLearningAgent(),
    'SARSA':       SARSAAgent(),
    'Entropy-RL':  EntropyRLAgent(),
}

print(f"{N_RUNS} runs × {N_EPISODES} episodes each")
metrics = run_multiple(env, agents, n_runs=N_RUNS, n_episodes=N_EPISODES)

plot_results(
    metrics,
    n_runs=N_RUNS,
    save_path='results/multi_run.png',
)
