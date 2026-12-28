# Phase 3 — Fixed parameter perturbations

Run from the project root in the Phase 2 environment.

~~~powershell
python -m experiments.parameters
python -m experiments.parameter_plots
python -m pytest -q
~~~

The experiment reads results/neural/policies.pt and checks its SHA-256 again
after simulation. Only results/parameters is written. There is no training.

## Pairing and controls

Trial k = 0,...,9 uses ten NumPy standard normal states from seed 1000+k
and one PyTorch CPU generator seeded 2000+k to draw a 10 by 1153 standard
normal matrix. Each row is independently normalized. Within a trial the
directions, initial states and agent labels are identical across graphs,
controllers, magnitudes and intervention subsets. Trials vary both sources
of randomness together. They cannot separate the two variance components.

For each affected agent, flatten weights and biases in module order and set
$d_i=\|\theta_i\|_2 v_i/\|v_i\|_2$, $\epsilon_i=r d_i$. Other rows are zero.
Parameters remain fixed throughout 1,000 synchronous updates. The raw policy
is the original Phase 2 network. The corrected policy subtracts its own
current output at zero, including after perturbation. At any constant state
the corrected action vanishes. Away from agreement its actions need not sum
to zero. Neither the correction nor the experiments imply mean conservation.

The all-agent condition covers all five graphs. Single-agent conditions
use star hub 0 versus leaf 1, and bridge endpoint 4 versus interior 1 in
the first clique. These are specific trained agents, so role differences
are confounded with policy identity and direction. The comparison always
uses the same graph, initial state and controller at r = 0.

## Derivatives

Write $s=-Lx$, $g_i(s)=m_i(s/20)$ and $h_i(s)=g_i(s)-c g_i(0)$,
where c is zero for raw and one for corrected. The chain rule gives

$$A_t=J_x F=I-\operatorname{diag}(m_i'(s_i/20)/20)L.$$

Row i of $B_t=J_\Theta F$ has only one nonzero block,
$\partial_{\theta_i}g_i(s_i)-c\partial_{\theta_i}g_i(0)$.
At fixed state the first-order action change is $B_t\epsilon$.
All derivatives are evaluated at baseline parameters and baseline states.
src/sensitivity.py uses reverse-mode autograd for the explicit blocks at
the first step and checks their contraction against forward-mode autograd.
The latter computes $B_t d$ directly over the full path. No parameter
Jacobian needs to be stored across all times.

Differentiating the recursion in r yields $y_0=0$ and
$y_{t+1}=A_ty_t+B_td$. The prediction is $r y_t$. The actual change is
$x_t(\Theta+rd)-x_t(\Theta)$. Taylor error is the RMS of their difference,
not the difference of their RMS norms. Smooth Tanh policies imply a local
$O(r^2)$ remainder for fixed finite horizon and direction, with constants
that may grow with the horizon.

## Neutral direction and finite-horizon bounds

Let $e=\mathbf1/\sqrt n$ and Q have orthonormal columns spanning its
orthogonal complement. Since $A_te=e$, a displacement $e a_t+Qz_t$ has
linearized dynamics

$$z_{t+1}=Q^TA_tQz_t+Q^TB_t\epsilon,$$
$$a_{t+1}=a_t+e^TA_tQz_t+e^TB_t\epsilon.$$

Thus the neutral mode cannot force disagreement, but disagreement may drive
the mean. The actual mean change is the neutral coordinate divided by
$\sqrt n$. The reported radius is that of $Q^TA_tQ$ along the reference.
A spectral radius below one alone does not bound products of changing,
possibly nonnormal matrices.

For a bound on the **actual** displacement, assume differentiability and
uniform induced 2-norm bounds $\|J_xF\|\le M,\|J_\Theta F\|\le K$ along
the segments between paired state-parameter points up to T. Integrating
the derivative on each segment gives
$\|\Delta x_{t+1}\|\le M\|\Delta x_t\|+K\|\epsilon\|$.
Identical initial states and iteration give

$$\|\Delta x_T\|\le K r\|d\|\sum_{j=0}^{T-1}M^j.$$

The sum is T for M = 1 and $(M^T-1)/(M-1)$ otherwise. For disagreement
alone the same proof applies with $M$ replaced by a uniform bound on
$\|Q^TJ_xFQ\|$ and K by a bound on $\|Q^TJ_\Theta F\|$, because the neutral
component cancels exactly. These conditional bounds are not estimates from
the sampled radii and do not certify global stability.

## Output dictionary

config.json contains seeds, versions, roles, checkpoint hash and magnitudes.
runs.csv contains one row per trial and condition. summary.csv gives means
and sample SD (divisor 9) within each condition. Repeated r = 0 controls
for different roles are the same paired references.

- relative is the maximum per-agent relative parameter norm, equal to r
  for every affected agent up to roundoff.
- action, action_linear, action_error use RMS across ten agents at the
  first update. They measure actual change, prediction and prediction error.
- trajectory, linear, taylor use RMS across ten agents and all 1,001 states.
- projected and projected_error remove the instantaneous mean of the change
  and Taylor residual respectively before taking the trajectory RMS.
- final_d and max_d measure RMS disagreement about the current mean. The
  maximum includes the initial state and can obscure later differences.
- extra_drift is the absolute difference of paired final means. target is
  final RMS error from the initial average.
- rho_initial, rho_last and rho_peak use baseline states 0, 999 and the
  maximum over 0 through 999. They repeat across magnitudes and roles.
- behavior and sensitivity plots show trial means at positive r on log axes.
  topology shows mean and sample SD. Error bars are descriptive, not bounds.
  No binary failure threshold is applied without a task-specific tolerance.

