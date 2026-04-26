# RL GridWorld - Model-Free Control Algorithms

Comparative study of Q-Learning, Expected SARSA, and Entropy-Regularized Q-Learning on an 8x8 stochastic GridWorld (Fox et al., 2016). MEL7118 course project.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
# Single training run with plots
python scripts/run_single.py

# Averaged over 10 runs
python scripts/run_multiple.py

# Parameter sweep
python scripts/param_sweep.py
python scripts/param_sweep_2.py

# Generate report figures
python scripts/generate_report_plots.py
```

## Project Structure

```
src/
  env/gridworld.py        # 8x8 GridWorld environment
  algorithms/
    base.py               # Base agent (Q-table, Boltzmann policy)
    q_learning.py         # Q-Learning
    sarsa.py              # Expected SARSA
    entropy_rl.py         # Entropy-Regularized Q-Learning
  models/transition.py    # Transition/cost matrices, optimal values, policy eval
  training/runner.py      # Training loop with per-algorithm hyperparameters
scripts/                  # Training, sweeps, and plot generation
report/                   # LaTeX source and compiled PDF
```

## Report

Pre-compiled PDF: `report/main.pdf`. To recompile:

```bash
cd report && tectonic main.tex
```
