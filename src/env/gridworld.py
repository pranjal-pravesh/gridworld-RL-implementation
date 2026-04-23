import numpy as np


class GridWorldEnv:
    """
    8x8 GridWorld from Fox (2016).
    Terminal state : [4, 4] (flat index 36).
    Blocked states : 15 cells listed in inv_state.

    Actions
    -------
    0  North       (row-1)
    1  North-East  (row-1, col+1)
    2  East        (col+1)
    3  South-East  (row+1, col+1)
    4  South       (row+1)
    5  South-West  (row+1, col-1)
    6  West        (col-1)
    7  North-West  (row-1, col-1)
    8  Stay
    """

    def __init__(self):
        self.state = None

        self.inv_state = [
            [1, 1], [1, 4],
            [2, 1], [2, 4],
            [3, 1], [3, 4], [3, 5], [3, 6],
            [4, 1], [4, 2], [4, 6],
            [5, 2], [5, 6],
            [6, 2], [6, 6],
        ]

        self.states_ind = {k: (i, j) for k, (i, j) in enumerate(
            (i, j) for i in range(8) for j in range(8)
        )}

        self._deltas = {
            0: (-1,  0), 1: (-1,  1), 2: ( 0,  1), 3: ( 1,  1),
            4: ( 1,  0), 5: ( 1, -1), 6: ( 0, -1), 7: (-1, -1),
            8: ( 0,  0),
        }
        self._sigma = 0.2

    # ------------------------------------------------------------------
    def _blocked(self, r, c):
        return [r, c] in self.inv_state

    def _out(self, r, c):
        return r < 0 or r > 7 or c < 0 or c > 7

    # ------------------------------------------------------------------
    def step(self, action):
        row, col = self.state
        done = False
        cost = 0

        if [row, col] == [4, 4]:
            return np.array([row, col]), cost, True, {}

        dr, dc = self._deltas[action]
        row += dr
        col += dc
        cost += 1 + np.random.normal(0, self._sigma)

        if [row, col] == [4, 4]:
            self.state = np.array([row, col])
            return self.state, cost, True, {}

        if self._out(row, col) or self._blocked(row, col):
            row, col = self.state
            cost += 1000 + np.random.normal(0, self._sigma)

        row_old, col_old = row, col

        # stochastic drift
        r = np.random.uniform()
        if   r <= 0.050:             row -= 1
        elif r <= 0.075:             row -= 1; col += 1
        elif r <= 0.125:             col += 1
        elif r <= 0.150:             row += 1; col += 1
        elif r <= 0.200:             row += 1
        elif r <= 0.225:             row += 1; col -= 1
        elif r <= 0.275:             col -= 1
        elif r <= 0.300:             row -= 1; col -= 1

        if (row, col) != (row_old, col_old):
            cost += 1 + np.random.normal(0, self._sigma)

        if [row, col] == [4, 4]:
            self.state = np.array([row, col])
            return self.state, cost, True, {}

        if self._out(row, col) or self._blocked(row, col):
            row, col = row_old, col_old
            cost -= 1 + np.random.normal(0, self._sigma)

        self.state = np.array([row, col])
        return self.state, cost, done, {}

    # ------------------------------------------------------------------
    def reset(self):
        while True:
            idx = np.random.randint(64)
            row, col = self.states_ind[idx]
            if [row, col] not in self.inv_state and [row, col] != [4, 4]:
                break
        self.state = np.array([row, col])
        return self.state

    def reset_to(self, state):
        """Reset to a specific (row, col) tuple."""
        self.state = np.array(state)
        return self.state
