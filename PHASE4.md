# Phase 4 — Graph perturbations

Run from the repository root with the Phase 2 environment.

~~~powershell
python -m experiments.topology
python -m experiments.topology_plots
python -m pytest -q
~~~

## Design

The Phase 2 checkpoint is read only and hash-checked. Compare classical
($\alpha=0.15$), raw neural and corrected neural ($\pi(s)-\pi(0)$) against
their own unmodified paths. NumPy seeds 1000–1009 generate standard normal
states. On two cliques of five, recenter each clique to −1 and +1 respectively,
or both to zero for the equal-means control. The star uses unmodified draws.
Graph seeds 3000–3009 generate a shuffled edge order per graph, a random
missing edge, a random node deletion and a random leaf attachment. Progressive
cuts use nested prefixes. All modes share the same states and edits.

Edits apply before initialization except mid_cut, which changes the graph
after 25 updates, before computing state 26. The horizon is 1,000 updates
except the 40-step weighted star stress test. Node IDs persist. New agent 10
starts at 2 with a separate copy of policy 1. It attaches to one random node
or to nodes 0 and 9. Deletion removes the corresponding policy row.
For original mean m, adding state a changes the classical target to
$(nm+a)/(n+1)$ and deleting state b changes it to $(nm-b)/(n-1)$ by summing
survivors. In disconnected graphs each component instead preserves its own
classical mean. Neural policies need not preserve either mean.

## Sensitivity

For incidence vector $b=e_i-e_j$, an edge weight change h contributes
$h(x_i-x_j)^2$ to the Laplacian quadratic form. Thus
$\Delta L=hbb^\top$ has rank one for nonzero h and norm $2|h|$.
Addition has positive h and deletion negative h. Weyl's inequality gives
$|\hat\lambda_k-\lambda_k|\le\|\Delta L\|_2$ for every ordered eigenvalue.
Each fixed-size edit is checked. No different-sized matrices are subtracted.

Set $\delta_t=\hat x_t-x_t$ and $\hat L=L+\Delta L$. Substituting
$\hat x_t=x_t+\delta_t$ into the classical update and subtracting gives exactly

$$\delta_{t+1}=(I-\alpha\hat L)\delta_t-\alpha\Delta Lx_t.$$

For neural control the signal difference is
$-L\delta_t-\Delta Lx_t-\Delta L\delta_t$. Dropping the product term and
linearizing the policy gives

$$\delta_{t+1}\approx (I-D_t L)\delta_t-D_t\Delta Lx_t.$$

Both predictions start at zero at the edit. Autograd computes
$D_t=\mathrm{diag}(m_i'(s_i/20)/20)$ on the corresponding unmodified path.
The constant output correction has zero state derivative. For the classical
system $\rho=\max_{k\ge2}|1-\alpha\lambda_k|$. Disconnection leaves a unit
mode. On connected graphs strict contraction requires $\alpha\lambda_{\max}<2$.
These classical quantities do not establish neural stability.

## Measurement and outputs

results/topology contains config.json, runs.csv (edits list endpoints and new
weights, ids list survivors), components.csv (component means, drift and
final RMS spread), summary.csv (means, sample SD and counts) and three
PDF/PNG figure pairs. Edge fraction counts changed undirected weights or
incidences divided by original edges. Node edits include incident edges.
Blank norms and predictions mean a changed dimension. Trajectory RMSE uses
all times including zero and only common IDs. Normalization divides by the
initial population SD of those IDs. A value of at least 0.1 flags a change
of one tenth of the starting spread, a descriptive sensitivity threshold,
not a universal failure boundary. Target RMS uses the edited initial mean.
Drift is absolute mean change. Hit is first global RMS disagreement at most
$10^{-6}$ at or after the edit, conditional on success, not sustained agreement.
Disconnection and loss of the upper spectral stability condition are separate
structural and dynamical flags. Prediction error is RMS of the vector residual.

## Findings

- Of 21 edges, deleting (0,1) or (4,5) gives the same norm 2. The former
  leaves one component and the latter two. Raw normalized deviation was
  0.00186 ± 0.0018 versus 0.765 ± 0.096. After the bridge cut its mean maximum
  within-component final spread was 0.000294 despite global spread 1.130.
- With equal starting clique means the same cut left classical final spread
  below $10^{-15}$ on average. Corrected spread averaged 0.000268 and raw
  spread 0.130. Delaying the distinct-means cut to step 25 reduced classical
  final spread from 1 to 0.307.
- Weights 1 and 0.5 gave classical mean hit times 301.5 and 529.7. At 0.2
  none hit by 1,000 despite connectivity. At 0.1 every mode crossed the
  empirical deviation threshold in all trials. Adding (0,9) reduced mean
  classical hit time to 139.7. Random cuts disconnected 3/10 at three edges,
  7/10 at ten and 10/10 at fifteen.
- Raw prediction residuals for reductions 0.0001, 0.001 and 0.01 averaged
  5.00e-10, 5.01e-8 and 5.04e-6. Full deletion gave predicted RMSE 0.0574
  versus measured 1.047. Classical recurrence errors outside the stress test
  were below 9e-15.
- Removing star hub 0 leaves nine isolates. Removing leaf 1 leaves a connected
  star. Raw normalized deviations averaged 0.990 and 0.0783. Removing clique
  articulation 4 versus interior 1 gave 0.786 and 0.134. Adding a connector
  shifted the classical target from zero to 2/11 despite faster agreement.
- For ten nodes an unweighted simple graph has largest eigenvalue at most
  10 by comparison with the complete graph. Adding weight 7 between star
  leaves 1 and 2 raises the largest eigenvalue from 10 to 15. The leaf
  difference gain becomes −1.25. At step 40 classical disagreement averaged
  2,710, versus about 1.55 for both neural controllers.

These results use one checkpoint, two graph families and ten paired trials.
Random edits and initial states vary together. Node effects include target
changes and policy identity. Large deviation can represent faster convergence.
Finite horizons, sampled weights and local derivatives give no universal
critical threshold or global neural stability certificate.
