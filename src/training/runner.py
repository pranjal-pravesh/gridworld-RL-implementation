import numpy as np

from src.models.transition import (
    P, C, S, A, INV_ST, TERMINAL, OPTIMAL_VALUES, N_STATES, policy_eval
)


_VALID_STATES = [s for s in range(N_STATES) if s not in INV_ST and s != TERMINAL]
_D = {(i, j): i * 8 + j for i in range(8) for j in range(8)}


def run_training(env, agents: dict, n_episodes=1500, beta_min=0.1, beta_max=7.0):
    """
    Train all agents for n_episodes, starting from the same state each episode.

    Parameters
    ----------
    env      : GridWorldEnv
    agents   : dict  {name: BaseAgent}  — all agents are trained in parallel
    n_episodes: int
    beta_min, beta_max : float  — beta schedule (low→high over episodes)

    Returns
    -------
    metrics : dict  {name: {'signed', 'abs', 'policy_eval'} each np.ndarray (n_episodes,)}
    """
    beta_arr = np.arange(beta_min, beta_max, (beta_max - beta_min) / n_episodes)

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

        beta    = beta_arr[ep]
        epsilon = 0.4

        for agent in agents.values():
            agent.run_episode(env, start_state, epsilon, _D, beta)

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

    Returns
    -------
    avg_metrics : same structure as run_training but values averaged over runs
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
