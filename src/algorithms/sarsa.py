import numpy as np
from .base import BaseAgent


class SARSAAgent(BaseAgent):
    """
    On-policy SARSA (Rummery & Niranjan, 1994).
    TD target uses the *actual* next action chosen by the current policy,
    making it on-policy unlike Q-Learning's greedy bootstrap.
    """

    def get_values(self):
        return np.min(self.Q, axis=1)

    def run_episode(self, env, start_state, epsilon, d, beta):
        env.reset_to(start_state)
        s     = d[start_state]
        count = np.ones((self.n_states, self.n_actions))

        # select first action before entering the loop (SARSA requirement)
        a = self.select_action(s, epsilon)

        for _ in range(300):
            count[s, a] += 1

            obs, cost, done, _ = env.step(a)
            s_pr = d[(int(obs[0]), int(obs[1]))]

            # decay epsilon then pick the NEXT action with the new epsilon
            epsilon *= 0.9
            a_pr    = self.select_action(s_pr, epsilon)

            lr = (1.0 / count[s, a]) ** 0.8
            self.Q[s, a] += lr * self.alpha * (
                cost + self.gamma * self.Q[s_pr, a_pr] - self.Q[s, a]
            )
            self._boltzmann_policy(s, beta)

            s, a = s_pr, a_pr
            if done:
                break
