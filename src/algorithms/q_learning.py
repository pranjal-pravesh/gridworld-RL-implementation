import numpy as np
from .base import BaseAgent


class QLearningAgent(BaseAgent):
    """
    Off-policy Q-Learning (Watkins, 1989).
    TD target uses greedy (min-Q) next action.
    Policy is represented as a Boltzmann distribution for action selection.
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

            a_greedy = np.argmin(self.Q[s_pr])
            lr       = (1.0 / count[s, a]) ** 0.8
            self.Q[s, a] += lr * self.alpha * (
                cost + self.gamma * self.Q[s_pr, a_greedy] - self.Q[s, a]
            )
            self._boltzmann_policy(s, beta)

            s        = s_pr
            epsilon *= 0.9
            if done:
                break
