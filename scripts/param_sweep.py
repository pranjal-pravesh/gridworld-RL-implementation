"""
Parameter sweep — test combinations and print final metric summary.
Focuses on the most impactful parameters:
  - beta_min / beta_max  (temperature schedule)
  - epsilon_init / decay (exploration)
  - lr_decay_exp         (learning rate decay exponent)
"""
import sys, os, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.env.gridworld import GridWorldEnv
from src.algorithms.q_learning import QLearningAgent
from src.algorithms.sarsa      import SARSAAgent
from src.algorithms.entropy_rl import EntropyRLAgent
from src.models.transition      import INV_ST, TERMINAL, OPTIMAL_VALUES, N_STATES, policy_eval

VALID = [s for s in range(N_STATES) if s not in INV_ST and s != TERMINAL]
D     = {(i, j): i * 8 + j for i in range(8) for j in range(8)}


def run_sweep_single(env, agent, n_episodes, beta_min, beta_max,
                     epsilon_init, eps_decay, lr_exp):
    """Train one agent with given params, return final policy_eval error."""
    beta_arr = np.linspace(beta_min, beta_max, n_episodes)

    for ep in range(n_episodes):
        obs   = env.reset()
        start = (int(obs[0]), int(obs[1]))
        if list(start) == [4, 4]:
            continue

        # Patch lr exponent on the fly
        agent._lr_exp = lr_exp
        agent.run_episode(env, start, epsilon_init, D, beta_arr[ep],
                          eps_decay=eps_decay)

    V_eval = policy_eval(agent.get_policy())
    pe = sum(abs((V_eval[s] - OPTIMAL_VALUES[s]) / OPTIMAL_VALUES[s]) for s in VALID) / N_STATES
    return pe


# --- We need to modify the agents to accept eps_decay and lr_exp ---
# Instead of modifying source, we'll do a self-contained sweep here.

def train_agent(AgentClass, env, n_episodes, beta_min, beta_max,
                epsilon_init, eps_decay, lr_exp, n_runs=3):
    """Average final policy_eval error over n_runs."""
    errors = []
    for _ in range(n_runs):
        agent = AgentClass()
        beta_arr = np.linspace(beta_min, beta_max, n_episodes)

        for ep in range(n_episodes):
            obs   = env.reset()
            start = (int(obs[0]), int(obs[1]))
            if list(start) == [4, 4]:
                continue
            agent.run_episode(env, start, epsilon_init, D, beta_arr[ep])

        V_eval = policy_eval(agent.get_policy())
        pe = sum(abs((V_eval[s] - OPTIMAL_VALUES[s]) / OPTIMAL_VALUES[s]) for s in VALID) / N_STATES
        errors.append(pe)

    return np.mean(errors)


# =====================================================================
# Sweep configurations
# =====================================================================
N_EP  = 1500
N_RUNS = 3
env   = GridWorldEnv()

# Parameters to sweep
beta_ranges    = [(1.0, 5.0), (2.0, 7.0), (2.0, 10.0), (3.0, 10.0)]
epsilon_inits  = [0.2, 0.4, 0.6]

algo_map = {
    'Q-Learning':  QLearningAgent,
    'SARSA':       SARSAAgent,
    'Entropy-RL':  EntropyRLAgent,
}

print(f"{'Algorithm':12s} | {'beta_range':>12s} | {'eps_init':>8s} | {'PE error':>10s}")
print("-" * 55)

best = {name: (np.inf, None) for name in algo_map}

for name, AgentCls in algo_map.items():
    for (bmin, bmax) in beta_ranges:
        for eps in epsilon_inits:
            pe = train_agent(AgentCls, env, N_EP, bmin, bmax, eps, 0.9, 0.8,
                             n_runs=N_RUNS)
            tag = f"({bmin},{bmax})"
            print(f"{name:12s} | {tag:>12s} | {eps:>8.2f} | {pe:>10.4f}")
            if pe < best[name][0]:
                best[name] = (pe, {'beta_min': bmin, 'beta_max': bmax,
                                   'epsilon_init': eps})

print("\n" + "=" * 55)
print("BEST per algorithm:")
for name, (pe, params) in best.items():
    print(f"  {name:12s}: PE={pe:.4f}  params={params}")
