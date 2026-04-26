"""
Test multiple SARSA variants to find the correct implementation.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import random
from src.env.gridworld import GridWorldEnv
from src.algorithms.base import BaseAgent
from src.models.transition import (
    INV_ST, TERMINAL, OPTIMAL_VALUES, N_STATES, policy_eval
)

VALID = [s for s in range(N_STATES) if s not in INV_ST and s != TERMINAL]
D = {(i, j): i * 8 + j for i in range(8) for j in range(8)}


# ---------------------------------------------------------------
# Variant 1: Current SARSA (persistent count)
# ---------------------------------------------------------------
class SARSA_Persistent(BaseAgent):
    def _init_tables(self):
        super()._init_tables()
        self.count = np.ones((self.n_states, self.n_actions))

    def reset(self):
        super().reset()
        self.count = np.ones((self.n_states, self.n_actions))

    def get_values(self): return np.min(self.Q, axis=1)

    def run_episode(self, env, start_state, epsilon, d, beta):
        env.reset_to(start_state)
        s = d[start_state]
        a = self.select_action(s, epsilon)
        for _ in range(300):
            self.count[s, a] += 1
            obs, cost, done, _ = env.step(a)
            s_pr = d[(int(obs[0]), int(obs[1]))]
            epsilon *= 0.9
            a_pr = self.select_action(s_pr, epsilon)
            lr = (1.0 / self.count[s, a]) ** 0.8
            self.Q[s, a] += lr * self.alpha * (
                cost + self.gamma * self.Q[s_pr, a_pr] - self.Q[s, a])
            self._boltzmann_policy(s, beta)
            s, a = s_pr, a_pr
            if done: break


# ---------------------------------------------------------------
# Variant 2: SARSA with per-episode count (same as Q-Learning)
# ---------------------------------------------------------------
class SARSA_PerEpisode(BaseAgent):
    def get_values(self): return np.min(self.Q, axis=1)

    def run_episode(self, env, start_state, epsilon, d, beta):
        env.reset_to(start_state)
        s = d[start_state]
        count = np.ones((self.n_states, self.n_actions))
        a = self.select_action(s, epsilon)
        for _ in range(300):
            count[s, a] += 1
            obs, cost, done, _ = env.step(a)
            s_pr = d[(int(obs[0]), int(obs[1]))]
            epsilon *= 0.9
            a_pr = self.select_action(s_pr, epsilon)
            lr = (1.0 / count[s, a]) ** 0.8
            self.Q[s, a] += lr * self.alpha * (
                cost + self.gamma * self.Q[s_pr, a_pr] - self.Q[s, a])
            self._boltzmann_policy(s, beta)
            s, a = s_pr, a_pr
            if done: break


# ---------------------------------------------------------------
# Variant 3: Expected SARSA (policy-weighted average)
# ---------------------------------------------------------------
class ExpectedSARSA(BaseAgent):
    def get_values(self): return np.min(self.Q, axis=1)

    def run_episode(self, env, start_state, epsilon, d, beta):
        env.reset_to(start_state)
        s = d[start_state]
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
                cost + self.gamma * expected_q - self.Q[s, a])
            self._boltzmann_policy(s, beta)

            s = s_pr
            epsilon *= 0.9
            if done: break


# ---------------------------------------------------------------
# Variant 4: SARSA with per-episode count + lower alpha
# ---------------------------------------------------------------
class SARSA_LowAlpha(BaseAgent):
    def __init__(self, **kwargs):
        super().__init__(alpha=0.5, **kwargs)

    def get_values(self): return np.min(self.Q, axis=1)

    def run_episode(self, env, start_state, epsilon, d, beta):
        env.reset_to(start_state)
        s = d[start_state]
        count = np.ones((self.n_states, self.n_actions))
        a = self.select_action(s, epsilon)
        for _ in range(300):
            count[s, a] += 1
            obs, cost, done, _ = env.step(a)
            s_pr = d[(int(obs[0]), int(obs[1]))]
            epsilon *= 0.9
            a_pr = self.select_action(s_pr, epsilon)
            lr = (1.0 / count[s, a]) ** 0.8
            self.Q[s, a] += lr * self.alpha * (
                cost + self.gamma * self.Q[s_pr, a_pr] - self.Q[s, a])
            self._boltzmann_policy(s, beta)
            s, a = s_pr, a_pr
            if done: break


# =====================================================================
# Run all variants
# =====================================================================
variants = {
    'SARSA-persistent':  SARSA_Persistent,
    'SARSA-per-episode': SARSA_PerEpisode,
    'Expected-SARSA':    ExpectedSARSA,
    'SARSA-alpha=0.5':   SARSA_LowAlpha,
}

N_EP   = 1500
N_RUNS = 5
env    = GridWorldEnv()

for vname, Cls in variants.items():
    pe_runs = []
    for run in range(N_RUNS):
        agent = Cls()
        beta_arr = np.linspace(4.0, 12.0, N_EP)

        for ep in range(N_EP):
            obs = env.reset()
            start = (int(obs[0]), int(obs[1]))
            if list(start) == [4, 4]: continue
            agent.run_episode(env, start, 0.4, D, beta_arr[ep])

        V_eval = policy_eval(agent.get_policy())
        pe = sum(abs((V_eval[s] - OPTIMAL_VALUES[s]) / OPTIMAL_VALUES[s]) for s in VALID) / N_STATES

        V = agent.get_values()
        signed = sum((V[s] - OPTIMAL_VALUES[s]) / OPTIMAL_VALUES[s] for s in VALID) / N_STATES
        pe_runs.append((pe, signed))

    avg_pe = np.mean([x[0] for x in pe_runs])
    avg_se = np.mean([x[1] for x in pe_runs])
    print(f'{vname:22s}  PE={avg_pe:.4f}  signed_err={avg_se:.3f}')
