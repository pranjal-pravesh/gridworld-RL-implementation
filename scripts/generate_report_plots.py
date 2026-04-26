"""Generate all plots needed for the report."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

from src.env.gridworld import GridWorldEnv
from src.algorithms.q_learning  import QLearningAgent
from src.algorithms.sarsa        import SARSAAgent
from src.algorithms.entropy_rl   import EntropyRLAgent
from src.training.runner         import run_multiple
from src.models.transition       import OPTIMAL_VALUES, INV_ST, TERMINAL

os.makedirs('results/report', exist_ok=True)

# =====================================================================
# 1. Gridworld diagram
# =====================================================================
def plot_gridworld():
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))

    inv = [(1,1),(1,4),(2,1),(2,4),(3,1),(3,4),(3,5),(3,6),
           (4,1),(4,2),(4,6),(5,2),(5,6),(6,2),(6,6)]
    terminal = (4, 4)

    for i in range(8):
        for j in range(8):
            if (i, j) in inv:
                color = '#2c2c2c'
            elif (i, j) == terminal:
                color = '#2ecc71'
            else:
                color = '#ecf0f1'
            rect = plt.Rectangle((j, 7 - i), 1, 1, linewidth=0.8,
                                  edgecolor='#7f8c8d', facecolor=color)
            ax.add_patch(rect)

            if (i, j) == terminal:
                ax.text(j + 0.5, 7 - i + 0.5, 'G', ha='center', va='center',
                        fontsize=14, fontweight='bold', color='white')
            elif (i, j) in inv:
                ax.text(j + 0.5, 7 - i + 0.5, 'X', ha='center', va='center',
                        fontsize=9, color='#666666')
            else:
                opt = OPTIMAL_VALUES[i * 8 + j]
                ax.text(j + 0.5, 7 - i + 0.5, f'{opt:.1f}', ha='center',
                        va='center', fontsize=7, color='#2c3e50')

    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels(range(8))
    ax.set_yticklabels(range(7, -1, -1))
    ax.set_xlabel('Column', fontsize=11)
    ax.set_ylabel('Row', fontsize=11)
    ax.set_title('8x8 GridWorld Environment (Fox 2016)', fontsize=12, pad=10)
    ax.set_aspect('equal')

    legend_elements = [
        mpatches.Patch(facecolor='#ecf0f1', edgecolor='#7f8c8d', label='Valid state'),
        mpatches.Patch(facecolor='#2c2c2c', edgecolor='#7f8c8d', label='Blocked state'),
        mpatches.Patch(facecolor='#2ecc71', edgecolor='#7f8c8d', label='Terminal (G)'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8,
              framealpha=0.9)

    plt.tight_layout()
    plt.savefig('results/report/gridworld.png', dpi=200, bbox_inches='tight')
    plt.savefig('results/report/gridworld.pdf', bbox_inches='tight')
    print('Saved gridworld diagram')

plot_gridworld()

# =====================================================================
# 2. Action diagram
# =====================================================================
def plot_actions():
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    arrows = {
        0: (0, 1, 'N'),   1: (0.7, 0.7, 'NE'), 2: (1, 0, 'E'),
        3: (0.7,-0.7,'SE'),4: (0,-1, 'S'),      5: (-0.7,-0.7,'SW'),
        6: (-1, 0, 'W'),  7: (-0.7,0.7,'NW'),
    }
    for a, (dx, dy, label) in arrows.items():
        ax.annotate('', xy=(dx*0.8, dy*0.8), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='->', lw=1.5, color='#2c3e50'))
        ax.text(dx*1.05, dy*1.05, f'{a}: {label}', ha='center', va='center',
                fontsize=8, color='#2c3e50')
    ax.plot(0, 0, 'o', color='#e74c3c', markersize=8, zorder=5)
    ax.text(0.15, -0.15, '8: Stay', fontsize=8, color='#e74c3c')
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Action Space (9 actions)', fontsize=11, pad=10)
    plt.tight_layout()
    plt.savefig('results/report/actions.png', dpi=200, bbox_inches='tight')
    plt.savefig('results/report/actions.pdf', bbox_inches='tight')
    print('Saved action diagram')

plot_actions()

# =====================================================================
# 3. Main comparison plots (10-run average) — report quality
# =====================================================================
def generate_main_plots():
    env    = GridWorldEnv()
    agents = {
        'Q-Learning':  QLearningAgent(),
        'SARSA':       SARSAAgent(),
        'Entropy-RL':  EntropyRLAgent(),
    }

    N_RUNS = 10
    N_EP   = 1500
    print(f'Running {N_RUNS} x {N_EP} episodes...')
    metrics = run_multiple(env, agents, n_runs=N_RUNS, n_episodes=N_EP)

    episodes = np.arange(N_EP)
    colors   = {'Q-Learning': '#2980b9', 'SARSA': '#e67e22', 'Entropy-RL': '#27ae60'}

    # --- Panel figure (3 subplots) ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    panels = [
        ('signed',      'Signed Relative Error',   'Relative Error'),
        ('abs',         'Absolute Relative Error',  'Absolute Relative Error'),
        ('policy_eval', 'Policy Evaluation Error',  'Policy Evaluation Error'),
    ]

    for ax, (key, title, ylabel) in zip(axes, panels):
        for name in agents:
            ax.plot(episodes, metrics[name][key], label=name,
                    color=colors[name], linewidth=1.2)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Episode', fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.4)

    fig.suptitle(f'Algorithm Comparison ({N_RUNS}-run average)', fontsize=13,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/report/comparison_all.png', dpi=200, bbox_inches='tight')
    plt.savefig('results/report/comparison_all.pdf', bbox_inches='tight')
    print('Saved comparison_all')

    # --- Individual large plots for each metric ---
    for key, title, ylabel in panels:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name in agents:
            ax.plot(episodes, metrics[name][key], label=name,
                    color=colors[name], linewidth=1.5)
        ax.set_title(f'{title} ({N_RUNS}-run average)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Episode', fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.savefig(f'results/report/{key}.png', dpi=200, bbox_inches='tight')
        plt.savefig(f'results/report/{key}.pdf', bbox_inches='tight')
        print(f'Saved {key}')

    # --- Policy eval zoomed (most important metric) ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in agents:
        ax.plot(episodes, metrics[name]['policy_eval'], label=name,
                color=colors[name], linewidth=1.5)
    ax.set_title(f'Policy Evaluation Error — Zoomed ({N_RUNS}-run average)',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Episode', fontsize=11)
    ax.set_ylabel('Policy Evaluation Error', fontsize=11)
    ax.set_ylim(0, 0.6)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig('results/report/policy_eval_zoomed.png', dpi=200, bbox_inches='tight')
    plt.savefig('results/report/policy_eval_zoomed.pdf', bbox_inches='tight')
    print('Saved policy_eval_zoomed')

generate_main_plots()

# =====================================================================
# 4. Parameter sensitivity heatmap
# =====================================================================
def plot_param_table():
    data = {
        'Q-Learning': [
            ((1.0,5.0), 0.2, 0.1022), ((1.0,5.0), 0.4, 0.0742), ((1.0,5.0), 0.6, 0.0792),
            ((2.0,7.0), 0.2, 0.0831), ((2.0,7.0), 0.4, 0.0811), ((2.0,7.0), 0.6, 0.0913),
            ((2.0,10.0),0.2, 0.0537), ((2.0,10.0),0.4, 0.0566), ((2.0,10.0),0.6, 0.0655),
            ((3.0,10.0),0.2, 0.0565), ((3.0,10.0),0.4, 0.0745), ((3.0,10.0),0.6, 0.0706),
        ],
        'SARSA': [
            ((1.0,5.0), 0.2, 0.4235), ((1.0,5.0), 0.4, 0.4329), ((1.0,5.0), 0.6, 0.4075),
            ((2.0,7.0), 0.2, 0.4859), ((2.0,7.0), 0.4, 0.4588), ((2.0,7.0), 0.6, 0.3904),
            ((2.0,10.0),0.2, 0.4557), ((2.0,10.0),0.4, 0.4153), ((2.0,10.0),0.6, 0.4353),
            ((3.0,10.0),0.2, 0.4860), ((3.0,10.0),0.4, 0.4367), ((3.0,10.0),0.6, 0.3681),
        ],
        'Entropy-RL': [
            ((1.0,5.0), 0.2, 0.0826), ((1.0,5.0), 0.4, 0.1058), ((1.0,5.0), 0.6, 0.1186),
            ((2.0,7.0), 0.2, 0.0649), ((2.0,7.0), 0.4, 0.0787), ((2.0,7.0), 0.6, 0.0918),
            ((2.0,10.0),0.2, 0.0926), ((2.0,10.0),0.4, 0.0688), ((2.0,10.0),0.6, 0.0800),
            ((3.0,10.0),0.2, 0.0848), ((3.0,10.0),0.4, 0.0666), ((3.0,10.0),0.6, 0.0796),
        ],
    }

    beta_labels = ['(1,5)', '(2,7)', '(2,10)', '(3,10)']
    eps_labels  = ['0.2', '0.4', '0.6']

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, (name, entries) in zip(axes, data.items()):
        grid = np.zeros((4, 3))
        for entry in entries:
            br, eps, pe = entry
            bi = [(1.0,5.0),(2.0,7.0),(2.0,10.0),(3.0,10.0)].index(br)
            ei = [0.2, 0.4, 0.6].index(eps)
            grid[bi, ei] = pe

        vmin = grid.min() * 0.9
        vmax = grid.max() * 1.1
        im = ax.imshow(grid, cmap='RdYlGn_r', aspect='auto', vmin=vmin, vmax=vmax)
        for i in range(4):
            for j in range(3):
                ax.text(j, i, f'{grid[i,j]:.3f}', ha='center', va='center',
                        fontsize=9, fontweight='bold')
        ax.set_xticks(range(3))
        ax.set_yticks(range(4))
        ax.set_xticklabels(eps_labels)
        ax.set_yticklabels(beta_labels)
        ax.set_xlabel(r'$\epsilon_0$', fontsize=11)
        ax.set_ylabel(r'$(\beta_{min}, \beta_{max})$', fontsize=11)
        ax.set_title(name, fontsize=12, fontweight='bold')
        fig.colorbar(im, ax=ax, shrink=0.8, label='PE Error')

    fig.suptitle('Parameter Sweep — Policy Evaluation Error (3-run avg)',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/report/param_sweep.png', dpi=200, bbox_inches='tight')
    plt.savefig('results/report/param_sweep.pdf', bbox_inches='tight')
    print('Saved param_sweep heatmap')

plot_param_table()

print('\nAll report plots generated in results/report/')
