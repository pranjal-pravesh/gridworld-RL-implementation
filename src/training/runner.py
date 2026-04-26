import numpy as np

from src.models.transition import (
    P, C, S, A, INV_ST, TERMINAL, OPTIMAL_VALUES, N_STATES, policy_eval
)


_VALID_STATES = [s for s in range(N_STATES) if s not in INV_ST and s != TERMINAL]
_D = {(i, j): i * 8 + j for i in range(8) for j in range(8)}

# Per-algorithm tuned defaults (from parameter sweep)
DEFAULT_PARAMS = {
    'Q-Learning':  {'beta_min': 2.0, 'beta_max': 10.0, 'epsilon': 0.3},
    'SARSA':       {'beta_min': 2.0, 'beta_max': 10.0, 'epsilon': 0.4},
    'Entropy-RL':  {'beta_min': 2.5, 'beta_max': 7.0,  'epsilon': 0.1},
}


def run_training(env, agents: dict, n_episodes=1500, agent_params: dict = None):
    """
    Train all agents for n_episodes, starting from the same state each episode.
    Each agent can have its own beta schedule and epsilon via agent_params.

    Parameters
    ----------
    env          : GridWorldEnv
    agents       : dict  {name: BaseAgent}
    n_episodes   : int
    agent_params : dict  {name: {'beta_min', 'beta_max', 'epsilon'}}
                   Falls back to DEFAULT_PARAMS, then global defaults.
    """
    if agent_params is None:
        agent_params = {}

    # Build per-agent beta arrays and epsilons
    beta_arrs = {}
    epsilons  = {}
    for name in agents:
        p    = agent_params.get(name, DEFAULT_PARAMS.get(name, {}))
        bmin = p.get('beta_min', 2.0)
        bmax = p.get('beta_max', 7.0)
        beta_arrs[name] = np.linspace(bmin, bmax, n_episodes)
        epsilons[name]  = p.get('epsilon', 0.4)

    metrics = {
        name: {
            'signed':      np.zeros(n_episodes),
            'abs':         np.zeros(n_episodes),
            'policy_eval': np.zeros(n_episodes),
        }
        for name in agents
    }

    for ep in range(n_episodes):
        obs         = env.reset()
        start_state = (int(obs[0]), int(obs[1]))
        if list(start_state) == [4, 4]:
            continue

        for name, agent in agents.items():
            agent.run_episode(env, start_state, epsilons[name], _D, beta_arrs[name][ep])

        # --- metrics ---
        for name, agent in agents.items():
            V      = agent.get_values()
            V_eval = policy_eval(agent.get_policy())

            signed = abs_ = pe = 0.0
            for st in _VALID_STATES:
                opt = OPTIMAL_VALUES[st]
                signed += (V[st]      - opt) / opt
                abs_   += abs((V[st]  - opt) / opt)
                pe     += abs((V_eval[st] - opt) / opt)

            n = N_STATES
            metrics[name]['signed'][ep]      = signed      / n
            metrics[name]['abs'][ep]         = abs_        / n
            metrics[name]['policy_eval'][ep] = pe          / n

    return metrics


def run_multiple(env, agents: dict, n_runs=10, n_episodes=1500, **kwargs):
    """
    Run training n_runs times (resetting agents each run) and average metrics.
    """
    accumulated = None

    for run in range(n_runs):
        print(f"Run {run + 1}/{n_runs}")
        for agent in agents.values():
            agent.reset()

        result = run_training(env, agents, n_episodes=n_episodes, **kwargs)

        if accumulated is None:
            accumulated = result
        else:
            for name in agents:
                for key in ('signed', 'abs', 'policy_eval'):
                    accumulated[name][key] += result[name][key]

    for name in agents:
        for key in ('signed', 'abs', 'policy_eval'):
            accumulated[name][key] /= n_runs

    return accumulated
