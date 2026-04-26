import numpy as np
from .base import BaseAgent


class SARSAAgent(BaseAgent):
    """
    Expected SARSA (Sutton & Barto, 2018, Section 6.6).

    Instead of bootstrapping off a single sampled next-action (which can be a
    catastrophic wall-hit), Expected SARSA uses the policy-weighted average:

        Q(s,a) <- Q(s,a) + alpha * [c + gamma * E_pi[Q(s',a')] - Q(s,a)]

    This eliminates the high-variance problem of regular SARSA in environments
    with large penalties while remaining on-policy. Expected SARSA is strictly
    better than regular SARSA: same expected update, lower variance.
    """

    def get_values(self):
        return np.min(self.Q, axis=1)

    def run_episode(self, env, start_state, epsilon, d, beta):
        env.reset_to(start_state)
        s     = d[start_state]
        count = np.ones((self.n_states, self.n_actions))

        for _ in range(300):
            a = self.select_action(s, epsilon)
            count[s, a] += 1

            obs, cost, done, _ = env.step(a)
            s_pr = d[(int(obs[0]), int(obs[1]))]

            # Expected value under current policy at s'
            expected_q = np.dot(self.mu[s_pr], self.Q[s_pr])

            lr = (1.0 / count[s, a]) ** 0.8
            self.Q[s, a] += lr * self.alpha * (
                cost + self.gamma * expected_q - self.Q[s, a]
            )
            self._boltzmann_policy(s, beta)

            s        = s_pr
            epsilon *= 0.9
            if done:
                break
