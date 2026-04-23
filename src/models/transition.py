import numpy as np

# ---------------------------------------------------------------------------
# State / action index maps
# ---------------------------------------------------------------------------
N_STATES  = 64
N_ACTIONS = 9

_states    = {k: (i, j) for k, (i, j) in enumerate((i, j) for i in range(8) for j in range(8))}
_states_pr = {v: k for k, v in _states.items()}

_action_deltas = {
    0: (-1,  0), 1: (-1,  1), 2: ( 0,  1), 3: ( 1,  1),
    4: ( 1,  0), 5: ( 1, -1), 6: ( 0, -1), 7: (-1, -1),
    8: ( 0,  0),
}

# Blocked states as flat indices
INV_ST = np.array([9, 17, 25, 33, 34, 42, 50, 12, 20, 28, 29, 30, 38, 46, 54])
TERMINAL = 36

S = np.arange(N_STATES)
A = np.arange(N_ACTIONS)

# ---------------------------------------------------------------------------
# Optimal values (Fox 2016, from the course notebook)
# ---------------------------------------------------------------------------
_optimal_grid = np.array([
    [4.4098, 3.8096, 3.8096, 3.8096, 3.8096, 4.4098, 4.9311, 5.3873],
    [4.4098,      0, 3.0288, 3.0288,      0, 4.4098, 4.9311, 5.3873],
    [4.8806,      0, 2.1455, 2.1455,      0, 5.0336, 5.0336, 5.4940],
    [5.2439,      0, 2.0294, 1.0000,      0,      0,      0, 5.1445],
    [4.9307,      0,      0, 1.0000,      0, 1.0000,      0, 4.7615],
    [4.4761, 4.4761,      0, 1.0000, 1.0000, 1.0000,      0, 4.3139],
    [4.3638, 3.7411,      0, 2.0988, 2.0988, 2.0988,      0, 3.7411],
    [4.3638, 3.7411, 3.0170, 3.0170, 3.0170, 3.0170, 3.0170, 3.7411],
])
OPTIMAL_VALUES = _optimal_grid.ravel()

# ---------------------------------------------------------------------------
# Build transition matrix P and cost matrix C
# ---------------------------------------------------------------------------
def _build_PC():
    P = np.zeros((N_STATES, N_STATES, N_ACTIONS))
    C = np.zeros((N_STATES, N_STATES, N_ACTIONS))

    for a in range(N_ACTIONS):
        for s in range(N_STATES):
            if s in INV_ST:
                continue

            s0, s1 = _states[s]

            if s == TERMINAL:
                P[s, s, a] = 1.0
                C[s, s, a] = 0.0
                continue

            dr, dc = _action_deltas[a]
            ns0, ns1 = s0 + dr, s1 + dc

            if a == 8:
                ns0, ns1, ns = s0, s1, s
                C[ns, s, a] = 1
            elif ns0 < 0 or ns0 > 7 or ns1 < 0 or ns1 > 7:
                ns0, ns1, ns = s0, s1, s
            else:
                ns = _states_pr[(ns0, ns1)]
                if ns == TERMINAL:
                    P[ns, s, a] = 1.0
                    C[ns, s, a] = 1.0
                    continue
                if ns in INV_ST:
                    ns0, ns1, ns = s0, s1, s

            ns0_old, ns1_old, ns_old = ns0, ns1, ns
            p = 0.0

            for di in range(8):
                ddr, ddc = _action_deltas[di]
                r2, c2 = ns0_old + ddr, ns1_old + ddc
                if 0 <= r2 <= 7 and 0 <= c2 <= 7:
                    ns2 = _states_pr[(r2, c2)]
                    if ns2 not in INV_ST:
                        if abs(ddr) + abs(ddc) == 1:
                            P[ns2, s, a]  = 0.05;  p += 0.05
                            C[ns2, s, a]  = 2 if ns_old != s else 1
                        else:
                            P[ns2, s, a]  = 0.025; p += 0.025
                            C[ns2, s, a]  = 2 if ns_old != s else 1

            P[ns_old, s, a] += 1.0 - p
            C[ns_old, s, a]  = 1.0

    return P, C


P, C = _build_PC()

# ---------------------------------------------------------------------------
# Policy evaluation
# ---------------------------------------------------------------------------
def policy_eval(policy, gamma=0.85, tol=1e-5, max_iter=500):
    """
    Evaluate a stochastic policy via iterative policy evaluation.

    Parameters
    ----------
    policy : np.ndarray, shape (N_STATES, N_ACTIONS)
    gamma  : discount factor
    tol    : relative convergence threshold
    max_iter: maximum iterations

    Returns
    -------
    V : np.ndarray, shape (N_STATES,)
    """
    AvC  = np.sum(P * C, axis=0)           # (N_STATES, N_ACTIONS)
    V    = np.zeros(N_STATES)
    V_old = np.full(N_STATES, np.inf)

    for _ in range(max_iter):
        tmp  = np.einsum('ijk,i->jk', P, V)  # (N_STATES, N_ACTIONS)
        V    = np.sum(policy * (AvC + gamma * tmp), axis=1)
        if np.linalg.norm(V - V_old) / (np.linalg.norm(V) + 1e-12) < tol:
            break
        V_old = V.copy()

    return V
