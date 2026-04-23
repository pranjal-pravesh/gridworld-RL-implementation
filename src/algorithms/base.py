import numpy as np
import random


class BaseAgent:
    """Common interface for all tabular RL agents."""

    def __init__(self, n_states=64, n_actions=9, gamma=0.85, alpha=1.0):
        self.n_states  = n_states
        self.n_actions = n_actions
        self.gamma     = gamma
        self.alpha     = alpha
        self._init_tables()

    def _init_tables(self):
        self.Q  = np.zeros((self.n_states, self.n_actions))
        self.mu = np.full((self.n_states, self.n_actions), 1.0 / self.n_actions)

    def select_action(self, state, epsilon):
        """Epsilon-greedy over the current Boltzmann policy."""
        if random.random() < epsilon:
            return np.random.randint(self.n_actions)
        return random.choices(range(self.n_actions), weights=self.mu[state])[0]

    def _boltzmann_policy(self, state, beta):
        Q_min    = np.min(self.Q[state])
        exp_vals = np.exp(-beta * (self.Q[state] - Q_min))
        if np.any(np.isinf(exp_vals)):
            self.mu[state]                   = 0.0
            self.mu[state, np.argmin(self.Q[state])] = 1.0
        else:
            self.mu[state] = exp_vals / exp_vals.sum()

    def get_policy(self):
        return self.mu

    def get_values(self):
        raise NotImplementedError

    def run_episode(self, env, start_state, epsilon, d, beta):
        raise NotImplementedError

    def reset(self):
        self._init_tables()
