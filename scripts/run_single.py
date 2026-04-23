"""Single training run — quick smoke-test / development."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.env.gridworld import GridWorldEnv
from src.algorithms.q_learning  import QLearningAgent
from src.algorithms.sarsa        import SARSAAgent
from src.algorithms.entropy_rl   import EntropyRLAgent
from src.training.runner         import run_training
from src.utils.plotting          import plot_results

N_EPISODES = 1500

env    = GridWorldEnv()
agents = {
    'Q-Learning':  QLearningAgent(),
    'SARSA':       SARSAAgent(),
    'Entropy-RL':  EntropyRLAgent(),
}

print(f"Single run — {N_EPISODES} episodes")
metrics = run_training(env, agents, n_episodes=N_EPISODES)

plot_results(
    metrics,
    n_runs=1,
    save_path='results/single_run.png',
)
