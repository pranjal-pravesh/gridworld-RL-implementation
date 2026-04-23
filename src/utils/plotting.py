import os
import numpy as np
import matplotlib.pyplot as plt

_PANEL_TITLES = {
    'signed':      'Signed Relative Error',
    'abs':         'Absolute Relative Error',
    'policy_eval': 'Policy Evaluation Error',
}
_Y_LABELS = {
    'signed':      'Relative Error',
    'abs':         'Absolute Relative Error',
    'policy_eval': 'Error',
}


def plot_results(metrics: dict, n_runs: int = 1, save_path: str = None):
    """
    Plot comparison curves for all agents across the 3 standard metrics.

    Parameters
    ----------
    metrics   : output of run_training / run_multiple
    n_runs    : number of averaged runs (shown in title)
    save_path : if given, saves the figure to this path instead of showing it
    """
    keys     = ('signed', 'abs', 'policy_eval')
    n_ep     = len(next(iter(metrics.values()))['signed'])
    episodes = np.arange(n_ep)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, key in zip(axes, keys):
        for name, data in metrics.items():
            ax.plot(episodes, data[key], label=name)
        ax.set_title(f"{_PANEL_TITLES[key]}  (runs={n_runs})")
        ax.set_xlabel('Episode')
        ax.set_ylabel(_Y_LABELS[key])
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Figure saved → {save_path}")
    else:
        plt.show()
