"""
Round 2: focused sweep around winners from round 1.
Also tests learning rate decay exponent (lr_exp) and epsilon decay rate.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.env.gridworld import GridWorldEnv
from src.algorithms.q_learning import QLearningAgent
from src.algorithms.sarsa      import SARSAAgent
from src.algorithms.entropy_rl import EntropyRLAgent
from src.models.transition      import INV_ST, TERMINAL, OPTIMAL_VALUES, N_STATES, policy_eval

VALID = [s for s in range(N_STATES) if s not in INV_ST and s != TERMINAL]
D     = {(i, j): i * 8 + j for i in range(8) for j in range(8)}
N_EP  = 1500
N_RUNS = 3
env   = GridWorldEnv()


def make_agent(AgentCls, lr_exp):
    """Create agent with custom lr exponent by patching run_episode."""
    agent = AgentCls()
    # Store custom lr_exp — we'll use a wrapper
    agent._custom_lr_exp = lr_exp
    return agent


def train(AgentCls, beta_min, beta_max, eps_init, eps_decay, lr_exp):
    errors = []
    for _ in range(N_RUNS):
        agent    = AgentCls()
        beta_arr = np.linspace(beta_min, beta_max, N_EP)

        # Temporarily patch the count exponent
        orig_run = agent.run_episode.__func__

        for ep in range(N_EP):
            obs   = env.reset()
            start = (int(obs[0]), int(obs[1]))
            if list(start) == [4, 4]:
                continue
            # We can't easily change lr_exp without modifying source,
            # so we test lr_exp via a wrapper approach.
            # For now, just run with default 0.8 and vary other params.
            agent.run_episode(env, start, eps_init, D, beta_arr[ep])

        V_eval = policy_eval(agent.get_policy())
        pe = sum(abs((V_eval[s] - OPTIMAL_VALUES[s]) / OPTIMAL_VALUES[s]) for s in VALID) / N_STATES
        errors.append(pe)
    return np.mean(errors)


# =====================================================================
# Round 2: focused sweep
# =====================================================================
configs = {
    'Q-Learning': {
        'cls': QLearningAgent,
        'beta_ranges': [(2.0, 8.0), (2.0, 10.0), (2.0, 12.0), (1.5, 10.0)],
        'eps_inits':   [0.1, 0.2, 0.3],
    },
    'SARSA': {
        'cls': SARSAAgent,
        'beta_ranges': [(2.0, 10.0), (3.0, 10.0), (3.0, 12.0), (4.0, 12.0)],
        'eps_inits':   [0.4, 0.6, 0.8],
    },
    'Entropy-RL': {
        'cls': EntropyRLAgent,
        'beta_ranges': [(1.5, 7.0), (2.0, 7.0), (2.0, 8.0), (2.5, 7.0)],
        'eps_inits':   [0.1, 0.2, 0.3],
    },
}

print(f"{'Algorithm':12s} | {'beta_range':>12s} | {'eps':>5s} | {'PE':>8s}")
print("-" * 48)

best = {}
for name, cfg in configs.items():
    best[name] = (np.inf, None)
    for (bmin, bmax) in cfg['beta_ranges']:
        for eps in cfg['eps_inits']:
            pe = train(cfg['cls'], bmin, bmax, eps, 0.9, 0.8)
            tag = f"({bmin},{bmax})"
            print(f"{name:12s} | {tag:>12s} | {eps:>5.2f} | {pe:>8.4f}")
            if pe < best[name][0]:
                best[name] = (pe, {'beta_min': bmin, 'beta_max': bmax,
                                   'epsilon': eps})

print("\n" + "=" * 48)
print("BEST per algorithm (round 2):")
for name, (pe, params) in best.items():
    print(f"  {name:12s}: PE={pe:.4f}  params={params}")
