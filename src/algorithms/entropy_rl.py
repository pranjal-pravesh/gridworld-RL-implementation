import numpy as np
from .base import BaseAgent


class EntropyRLAgent(BaseAgent):
    """
    Entropy-Regularized Q-Learning.
    Maintains a soft value V(s) = -1/β · log Σ_a exp(-β·Q(s,a))
    and bootstraps off V instead of min-Q, reducing overoptimism bias.
    """

    def _init_tables(self):
        super()._init_tables()
        self.V = np.zeros(self.n_states)

    def get_values(self):
        return self.V

    def reset(self):
        super().reset()
        self.V = np.zeros(self.n_states)

    def _soft_value(self, state, beta):
        Q_min    = np.min(self.Q[state])
        log_sum  = np.log(np.sum(np.exp(-beta * (self.Q[state] - Q_min))))
        self.V[state] = (-1.0 / beta) * (-beta * Q_min + log_sum)

        exp_vals       = np.exp(-beta * (self.Q[state] - Q_min))
        self.mu[state] = exp_vals / exp_vals.sum()

    def run_episode(self, env, start_state, epsilon, d, beta):
        env.reset_to(start_state)
        s     = d[start_state]
        count = np.ones((self.n_states, self.n_actions))

        for _ in range(300):
            a = self.select_action(s, epsilon)
            count[s, a] += 1

            obs, cost, done, _ = env.step(a)
            s_pr = d[(int(obs[0]), int(obs[1]))]

            lr = (1.0 / count[s, a]) ** 0.8
            self.Q[s, a] += lr * self.alpha * (
                cost + self.gamma * self.V[s_pr] - self.Q[s, a]
            )
            self._soft_value(s, beta)

            s        = s_pr
            epsilon *= 0.9
            if done:
                break
