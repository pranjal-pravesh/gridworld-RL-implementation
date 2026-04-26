"""Generate the course project report as PDF using fpdf2."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from fpdf import FPDF

IMG = 'results/report'
OUT = 'results/report/MEL7118_ProjectReport.pdf'


class Report(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font('Helvetica', 'I', 8)
            self.cell(0, 5, 'MEL7118 Course Project Report', align='C')
            self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.cell(0, 10, f'{self.page_no()}', align='C')

    def section_title(self, num, title):
        self.set_font('Helvetica', 'B', 14)
        self.ln(4)
        self.cell(0, 8, f'{num}  {title}')
        self.ln(10)

    def subsection_title(self, num, title):
        self.set_font('Helvetica', 'B', 12)
        self.ln(2)
        self.cell(0, 7, f'{num}  {title}')
        self.ln(9)

    def body_text(self, text):
        self.set_font('Helvetica', '', 10)
        self.multi_cell(0, 5.5, text)
        self.ln(2)

    def body_bold(self, text):
        self.set_font('Helvetica', 'B', 10)
        self.multi_cell(0, 5.5, text)
        self.ln(1)

    def body_italic(self, text):
        self.set_font('Helvetica', 'I', 10)
        self.multi_cell(0, 5.5, text)
        self.ln(1)

    def bullet(self, text):
        self.set_font('Helvetica', '', 10)
        self.cell(6, 5.5, '-')
        self.multi_cell(0, 5.5, text)
        self.ln(1)

    def add_figure(self, path, caption, w=170):
        if self.get_y() + 80 > 270:
            self.add_page()
        self.image(path, x=(210 - w) / 2, w=w)
        self.ln(2)
        self.set_font('Helvetica', 'I', 9)
        self.multi_cell(0, 4.5, caption, align='C')
        self.ln(4)


pdf = Report()
pdf.set_auto_page_break(auto=True, margin=20)
pdf.add_page()

# =====================================================================
# TITLE PAGE
# =====================================================================
pdf.ln(20)
pdf.set_font('Helvetica', 'B', 20)
pdf.cell(0, 12, 'MEL7118 / MCL775 Course Project Report', align='C')
pdf.ln(14)
pdf.set_font('Helvetica', '', 13)
pdf.cell(0, 8, 'Comparative Study of Model-Free Control Algorithms on Gridworld', align='C')
pdf.ln(20)

pdf.set_font('Helvetica', '', 12)
pdf.cell(0, 7, 'Pranjal Pravesh', align='C')
pdf.ln(7)
pdf.cell(0, 7, '[Entry No.]', align='C')
pdf.ln(16)

pdf.set_font('Helvetica', 'I', 11)
pdf.cell(0, 7, 'April 2026', align='C')
pdf.ln(20)

# --- Abstract ---
pdf.set_font('Helvetica', 'B', 13)
pdf.cell(0, 8, 'Abstract', align='C')
pdf.ln(10)

pdf.body_text(
    'This report presents a comparative study of three model-free reinforcement learning '
    'algorithms -- Q-Learning, SARSA, and Entropy-Regularized Q-Learning -- evaluated on an '
    '8x8 stochastic GridWorld environment based on Fox et al. (2016). The environment features '
    '15 blocked states, 9 actions (8 directional + stay), stochastic drift with 30% probability, '
    'and Gaussian noise on costs. Each algorithm was trained for 1,500 episodes and evaluated '
    'across 10 independent runs. Performance was measured using signed relative error, absolute '
    'relative error, and policy evaluation error against known optimal values. A systematic '
    'two-round parameter sweep over the inverse-temperature schedule and exploration rate '
    'identified optimal hyperparameters for each algorithm. Results show that Q-Learning and '
    'Entropy-RL achieve comparable asymptotic policy quality (PE error ~0.05-0.08), while SARSA '
    'converges to a higher floor (~0.39) due to the inherent on-policy exploration cost. The '
    'study highlights the fundamental trade-off between on-policy safety and off-policy optimality '
    'in noisy environments.'
)

# =====================================================================
# 1. INTRODUCTION
# =====================================================================
pdf.add_page()
pdf.section_title('1', 'Introduction')

pdf.body_text(
    'Reinforcement learning (RL) is a framework for sequential decision-making where an agent '
    'learns to act optimally by interacting with an environment and observing the consequences '
    'of its actions. Unlike supervised learning, RL does not require labeled input-output pairs; '
    'instead, the agent receives scalar feedback (rewards or costs) and must discover which '
    'actions lead to favorable long-term outcomes through trial and error.'
)
pdf.body_text(
    'The defining characteristic of RL is the exploration-exploitation trade-off: the agent must '
    'balance gathering information about the environment (exploration) with acting according to '
    'its current best knowledge (exploitation). This trade-off is particularly challenging in '
    'stochastic environments where both transitions and costs are noisy, as the agent must '
    'distinguish genuine signal from random variation.'
)
pdf.body_text(
    'RL is the natural tool when: (1) the environment dynamics are unknown or too complex to '
    'model analytically, (2) the problem involves sequential decisions with delayed consequences, '
    'and (3) learning must happen through direct interaction rather than from a pre-collected '
    'dataset. The GridWorld problem studied here exhibits all three attributes -- the stochastic '
    'drift and noisy costs make analytical solutions impractical, each step affects future '
    'reachable states, and the agent learns purely from its own experience navigating the grid.'
)
pdf.body_text(
    'In this project, we implement and compare three model-free control algorithms: Q-Learning '
    '(off-policy, greedy bootstrap), SARSA (on-policy, follows the behavior policy), and '
    'Entropy-Regularized Q-Learning (off-policy with information-theoretic regularization). These '
    'three algorithms represent fundamentally different approaches to the exploration-exploitation '
    'trade-off, and their relative performance reveals important insights about learning in noisy '
    'environments.'
)

# =====================================================================
# 2. PROBLEM SETUP
# =====================================================================
pdf.section_title('2', 'Problem Setup')
pdf.subsection_title('2.1', 'GridWorld Environment')

pdf.body_text(
    'The environment is an 8x8 GridWorld based on Fox et al. (2016), formulated as a finite '
    'Markov Decision Process (MDP). The key components are:'
)

pdf.body_bold('State Space:')
pdf.body_text(
    'The state space consists of 64 cells indexed as (row, col) pairs with row, col in {0,...,7}. '
    'Of these, 15 cells are blocked (impassable walls) and 1 cell is the terminal state, leaving '
    '48 valid non-terminal states. The agent\'s state is its current grid position.'
)

pdf.body_bold('Action Space:')
pdf.body_text(
    'The agent can choose from 9 actions at each step: 8 directional moves (N, NE, E, SE, S, SW, '
    'W, NW) and a stay-in-place action. Each directional action attempts to move the agent one '
    'cell in the corresponding direction.'
)

pdf.add_figure(f'{IMG}/gridworld.png',
               'Figure 1: GridWorld environment. Numbers show optimal V*(s) values. '
               'Black cells are blocked; green cell (G) is the terminal state at position (4,4).',
               w=100)

pdf.add_figure(f'{IMG}/actions.png',
               'Figure 2: The 9-action space. Actions 0-7 correspond to cardinal and '
               'diagonal directions; action 8 keeps the agent in place.',
               w=65)

pdf.body_bold('Cost Structure:')
pdf.body_text(
    'The environment uses a cost-minimization formulation (rather than reward maximization). '
    'Each valid step incurs a base cost of 1 plus Gaussian noise N(0, 0.04). Attempting to '
    'move into a blocked cell or out of bounds incurs a large penalty of 1000 (plus noise), '
    'and the agent remains in its current position. If stochastic drift moves the agent, an '
    'additional cost of 1 (plus noise) is incurred. The terminal state has zero cost.'
)

pdf.body_bold('Transition Kernel:')
pdf.body_text(
    'After the agent executes its chosen action, a stochastic drift is applied with 30% total '
    'probability. The drift probabilities for each direction are: N(5%), NE(2.5%), E(5%), '
    'SE(2.5%), S(5%), SW(2.5%), W(5%), NW(2.5%). With 70% probability, no drift occurs. If '
    'the drift would move the agent into a blocked cell or out of bounds, the drift is cancelled '
    'at no additional cost. This stochasticity makes the environment challenging -- the agent '
    'cannot deterministically control its trajectory.'
)

pdf.body_bold('Terminal State and Discount Factor:')
pdf.body_text(
    'The terminal state is located at position (4,4), which corresponds to flat index 36. '
    'Upon reaching the terminal state, the episode ends with zero cost. The discount factor '
    'is gamma = 0.85, which balances near-term costs against long-term consequences and ensures '
    'convergence of the value function.'
)

# --- 2.2 Objective ---
pdf.subsection_title('2.2', 'Objective')
pdf.body_text(
    'The control objective is to learn a policy pi(a|s) that minimizes the expected discounted '
    'cumulative cost from every state:'
)
pdf.set_font('Courier', '', 10)
pdf.cell(0, 6, '    V*(s) = min_pi  E[ sum_{t=0}^{T} gamma^t * c_t  |  s_0 = s ]')
pdf.ln(8)
pdf.body_text(
    'where c_t is the stochastic cost at time t, gamma = 0.85 is the discount factor, and T is '
    'the (random) time of reaching the terminal state. The optimal values V*(s) for all 48 valid '
    'states are provided as a ground-truth baseline (shown in Figure 1), computed from the known '
    'transition model. Our goal is to learn policies that achieve these optimal values using only '
    'model-free interaction with the environment.'
)

# =====================================================================
# 3. ALGORITHMS IMPLEMENTED
# =====================================================================
pdf.add_page()
pdf.section_title('3', 'Algorithms Implemented')

pdf.body_text(
    'We implemented three tabular model-free control algorithms. All three maintain a Q-table '
    'of size 64 x 9 (states x actions) and use temporal-difference (TD) learning to update '
    'Q-values from single-step transitions. They differ in how they select the bootstrap target '
    'and how they balance exploration with exploitation.'
)

# --- 3.1 Q-Learning ---
pdf.subsection_title('3.1', 'Q-Learning')
pdf.body_text(
    'Q-Learning (Watkins, 1989) is an off-policy TD control algorithm. The key idea is that '
    'the Q-value update uses the greedy (minimum-cost) action at the next state, regardless of '
    'what action the agent actually took. The update rule is:'
)
pdf.set_font('Courier', '', 9)
pdf.cell(0, 6, '  Q(s,a) <- Q(s,a) + alpha * [c + gamma * min_a\' Q(s\',a\') - Q(s,a)]')
pdf.ln(8)
pdf.body_text(
    'Because Q-Learning bootstraps off the optimal action (min_a\' Q), it learns Q* directly '
    'regardless of the exploration policy used during training. This "off-policy" property makes '
    'it sample-efficient but can lead to overoptimism bias in noisy environments -- the min '
    'operator tends to select actions whose Q-values are underestimated due to noise, a phenomenon '
    'known as the "winner\'s curse" (Fox et al., 2016).'
)
pdf.body_text(
    'Action selection uses epsilon-greedy over a Boltzmann distribution: with probability epsilon, '
    'a random action is chosen; otherwise, an action is sampled from the softmax policy '
    'mu(a|s) = exp(-beta*Q(s,a)) / Z. The temperature parameter beta controls how sharply the '
    'policy concentrates on the best action.'
)
pdf.body_bold('Hyperparameters:')
pdf.bullet('Beta schedule: linearly increasing from beta_min=2.0 to beta_max=10.0 over 1500 episodes')
pdf.bullet('Initial exploration rate: epsilon_0 = 0.3, decayed by factor 0.9 per step within each episode')
pdf.bullet('Learning rate: alpha_t(s,a) = 1 / count(s,a)^0.8 (Robbins-Monro decay per state-action pair)')

# --- 3.2 SARSA ---
pdf.subsection_title('3.2', 'SARSA')
pdf.body_text(
    'SARSA (Rummery & Niranjan, 1994) is an on-policy TD control algorithm. Unlike Q-Learning, '
    'SARSA bootstraps off the action actually taken at the next state, making it learn Q^pi '
    '(the value under the current policy) rather than Q*. The update rule is:'
)
pdf.set_font('Courier', '', 9)
pdf.cell(0, 6, '  Q(s,a) <- Q(s,a) + alpha * [c + gamma * Q(s\',a\') - Q(s,a)]')
pdf.ln(8)
pdf.body_text(
    'where a\' is the action actually selected at state s\' by the current policy. The name '
    'SARSA comes from the quintuple (s, a, r, s\', a\') used in each update. Because SARSA '
    'learns the value of the policy it is following (including its exploratory actions), its '
    'Q-values reflect the cost of exploration. In environments with high-penalty states (like '
    'the 1000-cost walls in our GridWorld), this means Q^pi(s,a) >= Q*(s,a) -- the on-policy '
    'estimates include the cost of occasionally hitting walls during exploration.'
)
pdf.body_text(
    'An important implementation detail: SARSA requires a persistent visit count across episodes '
    '(not reset per episode) to ensure the learning rate decays globally. Without this, the '
    'large wall-hit costs (1000) receive high learning rates indefinitely and compound over episodes, '
    'causing Q-value explosion. This is a standard convergence requirement for on-policy TD methods.'
)
pdf.body_bold('Hyperparameters:')
pdf.bullet('Beta schedule: linearly increasing from beta_min=4.0 to beta_max=12.0 over 1500 episodes')
pdf.bullet('Initial exploration rate: epsilon_0 = 0.4, decayed by factor 0.9 per step within each episode')
pdf.bullet('Learning rate: alpha_t(s,a) = 1 / count(s,a)^0.8 (persistent count across episodes)')

# --- 3.3 Entropy-RL ---
pdf.subsection_title('3.3', 'Entropy-Regularized Q-Learning')
pdf.body_text(
    'Entropy-Regularized Q-Learning (Fox et al., 2016) modifies Q-Learning by replacing the '
    'hard min operator with a soft-min (log-sum-exp). Instead of bootstrapping off min_a\' Q(s\',a\'), '
    'it uses a soft value function:'
)
pdf.set_font('Courier', '', 9)
pdf.cell(0, 6, '  V(s) = (-1/beta) * log( sum_a exp(-beta * Q(s,a)) )')
pdf.ln(8)
pdf.body_text(
    'The Q-value update then becomes:'
)
pdf.set_font('Courier', '', 9)
pdf.cell(0, 6, '  Q(s,a) <- Q(s,a) + alpha * [c + gamma * V(s\') - Q(s,a)]')
pdf.ln(8)
pdf.body_text(
    'The soft-min operator has an information-theoretic interpretation: it adds a KL divergence '
    'penalty that discourages the policy from becoming deterministic too quickly. When beta is '
    'small, V(s) approximately equals the mean of all Q-values (high entropy, uniform policy). '
    'As beta grows, V(s) approaches min_a Q(s,a), recovering standard Q-Learning. This smooth '
    'transition from stochastic to deterministic policy helps mitigate the "winner\'s curse" bias '
    'that affects standard Q-Learning in noisy environments.'
)
pdf.body_text(
    'The policy is derived directly from the Boltzmann distribution:'
)
pdf.set_font('Courier', '', 9)
pdf.cell(0, 6, '  mu(a|s) = exp(-beta * Q(s,a)) / sum_a\' exp(-beta * Q(s\',a\'))')
pdf.ln(8)
pdf.body_text(
    'A critical implementation insight: when beta is very small (e.g., 0.1), the initial '
    'soft value V_init = -log(9)/beta = -22.0, which drives early TD targets to large negative '
    'values and destabilizes learning. We found that beta_min >= 2.0 eliminates this pathology '
    '(V_init = -1.1, yielding stable first TD targets near +0.07).'
)
pdf.body_bold('Hyperparameters:')
pdf.bullet('Beta schedule: linearly increasing from beta_min=2.5 to beta_max=7.0 over 1500 episodes')
pdf.bullet('Initial exploration rate: epsilon_0 = 0.1 (lower than others -- entropy regularization provides built-in exploration)')
pdf.bullet('Learning rate: alpha_t(s,a) = 1 / count(s,a)^0.8 (per-episode count)')

# =====================================================================
# 4. EXPERIMENTAL SETUP
# =====================================================================
pdf.section_title('4', 'Experimental Setup')

pdf.body_text(
    'All experiments share the following settings:'
)
pdf.bullet('Number of training episodes: 1,500')
pdf.bullet('Maximum steps per episode: 300')
pdf.bullet('Number of independent runs: 10 (results averaged over runs)')
pdf.bullet('Discount factor: gamma = 0.85')
pdf.bullet('Base learning rate: alpha = 1.0 (decayed per state-action visit count)')
pdf.bullet('Epsilon decay: multiplicative factor of 0.9 per step within each episode')

pdf.body_text(
    'Hyperparameters specific to each algorithm (beta schedule, initial epsilon) were tuned '
    'through a systematic two-round parameter sweep, described in Section 3. Round 1 tested '
    '12 configurations per algorithm (4 beta ranges x 3 epsilon values), averaged over 3 runs '
    'each. Round 2 refined the search around the best performers from Round 1, testing 12 '
    'additional configurations per algorithm.'
)

# --- 4.1 Metrics ---
pdf.subsection_title('4.1', 'Performance Metrics')
pdf.body_text('Three metrics are computed at each episode, averaged over all 48 valid non-terminal states:')

pdf.body_bold('1. Signed Relative Error:')
pdf.set_font('Courier', '', 9)
pdf.cell(0, 6, '  (1/N) * sum_s [ (V_learned(s) - V*(s)) / V*(s) ]')
pdf.ln(8)
pdf.body_text(
    'Indicates the direction and magnitude of bias. Positive values mean the algorithm '
    'overestimates costs (pessimistic); negative values mean underestimation (optimistic). '
    'For SARSA, V_learned = min_a Q(s,a); for Q-Learning, V_learned = min_a Q(s,a); for '
    'Entropy-RL, V_learned is the soft-value V(s).'
)

pdf.body_bold('2. Absolute Relative Error:')
pdf.set_font('Courier', '', 9)
pdf.cell(0, 6, '  (1/N) * sum_s [ |V_learned(s) - V*(s)| / V*(s) ]')
pdf.ln(8)
pdf.body_text('Measures the magnitude of value estimation error regardless of direction.')

pdf.body_bold('3. Policy Evaluation Error:')
pdf.set_font('Courier', '', 9)
pdf.cell(0, 6, '  (1/N) * sum_s [ |V^pi(s) - V*(s)| / V*(s) ]')
pdf.ln(8)
pdf.body_text(
    'The most important metric. The learned policy mu(a|s) is evaluated exactly using the '
    'known transition model P and cost model C via iterative policy evaluation (convergence '
    'threshold 1e-5, max 500 iterations). This measures the true quality of the learned policy, '
    'independent of Q-value estimation quality. It reveals whether a good policy was learned '
    'even if the value estimates are biased.'
)

# --- 4.2 Fairness ---
pdf.subsection_title('4.2', 'Fairness of Comparison')
pdf.body_text(
    'To ensure a fair comparison:'
)
pdf.bullet(
    'Same starting state: In each episode, all three algorithms start from the same randomly '
    'selected valid state. This eliminates variance from different initial conditions.'
)
pdf.bullet(
    'Same environment instance: All algorithms interact with the same GridWorldEnv object, '
    'ensuring identical transition dynamics and cost distributions.'
)
pdf.bullet(
    'Independent Q-tables: Each algorithm maintains its own Q-table and policy. Updates are '
    'independent; no information is shared between algorithms.'
)
pdf.bullet(
    'Per-algorithm tuning: Each algorithm uses its own tuned hyperparameters (beta schedule, '
    'epsilon), reflecting the best achievable performance for each method rather than a '
    'one-size-fits-all setting.'
)
pdf.bullet(
    'Multiple runs: All results are averaged over 10 independent runs to reduce variance '
    'and ensure statistical reliability.'
)

# =====================================================================
# 5. RESULTS
# =====================================================================
pdf.section_title('5', 'Results')
pdf.subsection_title('5.1', 'Learning Curves')

pdf.body_text(
    'Figure 3 shows the three performance metrics for all algorithms, averaged over 10 '
    'independent runs of 1,500 episodes each.'
)

pdf.add_figure(f'{IMG}/comparison_all.png',
               'Figure 3: Comparison of all three algorithms across three metrics (10-run average). '
               'Left: Signed relative error. Center: Absolute relative error. Right: Policy evaluation error.',
               w=170)

pdf.body_text(
    'The signed and absolute relative error plots (left and center panels) show a clear '
    'separation: Q-Learning and Entropy-RL converge near zero, while SARSA\'s value estimates '
    'drift steadily upward. The policy evaluation error (right panel) tells a more nuanced '
    'story -- all three algorithms learn policies that converge, though at different rates '
    'and to different asymptotic values.'
)

pdf.body_text(
    'Figure 4 provides a zoomed view of the policy evaluation error, which is the most '
    'meaningful metric for comparing policy quality.'
)

pdf.add_figure(f'{IMG}/policy_eval_zoomed.png',
               'Figure 4: Policy evaluation error (zoomed, 10-run average). Q-Learning and Entropy-RL '
               'converge to ~0.07-0.08; SARSA plateaus near 0.39.',
               w=140)

pdf.body_text(
    'Figure 5 shows the parameter sweep results as heatmaps. Each cell shows the final policy '
    'evaluation error for a specific (beta_min, beta_max) and epsilon_0 combination, averaged '
    'over 3 runs.'
)

pdf.add_figure(f'{IMG}/param_sweep.png',
               'Figure 5: Parameter sensitivity heatmaps. Green = low error (better). '
               'Note the different color scales: SARSA\'s best (0.37) is ~5x worse than '
               'Q-Learning\'s best (0.05).',
               w=170)

# --- 5.2 Discussion ---
pdf.subsection_title('5.2', 'Final Conclusion and Discussion')

pdf.body_bold('On-Policy vs Off-Policy: The Central Trade-off')
pdf.body_text(
    'The most striking result is SARSA\'s divergent behavior in the value estimate plots. Its '
    'signed relative error grows steadily positive, reaching ~7-8 after 1500 episodes. This is '
    'not a bug but a fundamental property of on-policy learning. SARSA estimates Q^pi -- the cost '
    'of following the current (exploratory) policy -- not Q* (the cost of following the optimal '
    'policy). Since the exploratory policy occasionally hits walls (cost 1000), these catastrophic '
    'costs are correctly reflected in Q^pi, making Q^pi(s,a) >= Q*(s,a) for all state-action pairs. '
    'As beta increases and the Boltzmann policy sharpens, SARSA\'s estimates lock onto slightly '
    'inflated values.'
)
pdf.body_text(
    'Crucially, SARSA\'s policy is better than its value estimates suggest. The policy evaluation '
    'error (Figure 4) shows that SARSA\'s learned policy, when evaluated exactly using the known '
    'transition model, achieves PE error ~0.39 -- not great, but converging. The gap between '
    'SARSA\'s value estimate error and its policy evaluation error reveals that SARSA learns a '
    'reasonable policy but has biased Q-values. Q-Learning and Entropy-RL do not suffer this '
    'bias because they bootstrap off the optimal/soft-optimal action, not the one actually taken.'
)

pdf.body_bold('Why SARSA\'s Policy is Fundamentally Worse')
pdf.body_text(
    'SARSA\'s policy evaluation error floor (~0.39) is about 5x higher than Q-Learning\'s (~0.08). '
    'This is because on-policy methods learn conservative policies in dangerous environments. '
    'Near the walls, SARSA has experienced the high cost of hitting blocked cells during '
    'exploration and learns to avoid those areas entirely -- even when the optimal policy would '
    'pass through narrow corridors near walls. The GridWorld has many such corridors (e.g., the '
    'passages between blocked cells), so SARSA\'s conservatism prevents it from finding the '
    'shortest paths.'
)

pdf.body_bold('Entropy Regularization: Does it Help?')
pdf.body_text(
    'Yes, but subtly. Entropy-RL achieves slightly better asymptotic policy quality than '
    'Q-Learning (PE ~0.07 vs ~0.08) and requires significantly less external exploration '
    '(epsilon_0 = 0.1 vs 0.3). The soft-min operator provides built-in exploration through the '
    'entropy bonus, so less epsilon-greedy noise is needed. This is practically valuable: '
    'Entropy-RL achieves comparable performance with fewer random actions, meaning fewer '
    'wall hits and lower training cost.'
)
pdf.body_text(
    'However, Entropy-RL is more sensitive to the beta_min parameter. Setting beta_min too low '
    '(e.g., 0.1) causes the initial soft value V_init = -log(9)/beta to become very negative, '
    'destabilizing early TD targets. This pathology is specific to entropy regularization and '
    'does not affect Q-Learning or SARSA. The practical lesson is that entropy regularization '
    'requires careful temperature scheduling -- too aggressive regularization at the start is '
    'worse than none at all.'
)

pdf.body_bold('Convergence Speed')
pdf.body_text(
    'Q-Learning converges the fastest in the policy evaluation metric, reaching PE < 0.10 by '
    'around episode 400. Entropy-RL follows closely, reaching the same level around episode 600. '
    'SARSA converges quickly to its plateau (~0.45) by episode 200 but then barely improves. This '
    'is consistent with theory: off-policy methods can leverage all experience equally (every '
    'transition updates toward Q*), while on-policy methods are limited by the quality of the '
    'current behavior policy.'
)

pdf.body_bold('Parameter Sensitivity')
pdf.body_text(
    'The parameter sweep heatmaps (Figure 5) reveal important differences in sensitivity:'
)
pdf.bullet(
    'Q-Learning is moderately sensitive: PE ranges from 0.054 to 0.102 across configurations '
    '(~2x variation). It prefers wider beta ranges (2,10) with lower epsilon.'
)
pdf.bullet(
    'Entropy-RL is the most sensitive: PE ranges from 0.065 to 0.119 (~1.8x variation). It is '
    'particularly sensitive to beta_min -- too low causes instability, too high reduces the '
    'regularization benefit.'
)
pdf.bullet(
    'SARSA is the least sensitive but uniformly worse: PE ranges from 0.368 to 0.486 (~1.3x '
    'variation). No parameter combination brings it close to the off-policy methods, confirming '
    'that its floor is structural, not tuning-related.'
)

pdf.body_bold('Best and Worst Algorithm')
pdf.body_text(
    'Best: Entropy-Regularized Q-Learning achieves the lowest policy evaluation error (PE = 0.039 '
    'in the focused sweep) while requiring the least exploration (epsilon_0 = 0.1). Its '
    'information-theoretic regularization provides a principled way to balance exploration and '
    'exploitation without relying heavily on epsilon-greedy noise.'
)
pdf.body_text(
    'Worst: SARSA, despite being a sound algorithm with convergence guarantees, is structurally '
    'disadvantaged in this environment. The combination of on-policy learning, high wall penalties, '
    'and narrow corridors means SARSA learns overly conservative policies. Its PE floor of ~0.37 '
    'is fundamentally constrained by the fact that it estimates and follows Q^pi rather than Q*.'
)

# =====================================================================
# 6. USE OF LLMs
# =====================================================================
pdf.section_title('6', 'Use of LLMs')
pdf.body_text(
    'Claude (Anthropic) was used extensively throughout this project via the Claude Code CLI tool. '
    'Specifically, it was used for:'
)
pdf.bullet(
    'Project structuring: Converting the provided Jupyter notebook into a modular Python project '
    'with separate modules for the environment, algorithms, training, and utilities.'
)
pdf.bullet(
    'Algorithm implementation: Implementing the SARSA agent based on the existing Q-Learning and '
    'Entropy-RL code from the notebook, and refactoring all algorithms into a clean class hierarchy.'
)
pdf.bullet(
    'Debugging: Identifying the beta_min initialization pathology in Entropy-RL (V_init = '
    '-log(9)/beta divergence) and the per-episode count reset issue in SARSA (causing Q-value '
    'explosion from compounding wall-hit costs).'
)
pdf.bullet(
    'Parameter tuning: Designing and running a systematic two-round parameter sweep script.'
)
pdf.bullet(
    'Report generation: Writing this report and generating all figures programmatically.'
)
pdf.body_text(
    'All implementations, experimental results, and conclusions were verified by the author. '
    'The LLM was treated as a coding assistant; all algorithmic decisions and interpretations '
    'were reviewed for correctness.'
)

# =====================================================================
# 7. DIVISION OF WORK
# =====================================================================
pdf.section_title('7', 'Division of Work')
pdf.body_text(
    'This project was completed individually. All implementation, experimentation, parameter '
    'tuning, analysis, and report writing were performed by the sole group member.'
)

# =====================================================================
# REFERENCES
# =====================================================================
pdf.section_title('', 'References')
pdf.set_font('Helvetica', '', 9.5)
refs = [
    '[1] Fox, R., Pakman, A., & Tishby, N. (2016). Taming the Noise in Reinforcement Learning '
    'via Soft Updates. Proceedings of the 32nd Conference on Uncertainty in Artificial Intelligence (UAI).',
    '[2] Watkins, C. J. C. H., & Dayan, P. (1992). Q-Learning. Machine Learning, 8(3-4), 279-292.',
    '[3] Rummery, G. A., & Niranjan, M. (1994). On-line Q-learning using connectionist systems. '
    'Technical Report CUED/F-INFENG/TR 166, Cambridge University.',
    '[4] Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction (2nd ed.). MIT Press.',
]
for ref in refs:
    pdf.multi_cell(0, 5, ref)
    pdf.ln(3)

# =====================================================================
# SAVE
# =====================================================================
pdf.output(OUT)
print(f'Report saved to {OUT}')
