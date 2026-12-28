# Scientific audit of Phases 1–4

**Decision — revise before submission.** The code supports a finite-horizon
case study. No material error was found in the update equations or the two
headline computations. The scope of inference and presentation of convergence
need correction before submission. This audit covers the repository through
99d9475 plus the changes below.

## Critical issues

1. **Specify the estimand.** The reported 3,684× is **3,684.81×** (3,685×
   rounded). This is a ratio of mean path trajectory RMSEs at 1% all-agent
   perturbation over 1,001 states, each relative to its own controller's
   unperturbed path. It is not a general robustness improvement, a target
   accuracy ratio or a stability margin. Subtracting the perturbed zero
   output exactly cancels output bias and removes a potentially persistent
   input-independent action. Equal parameter norms need not produce equal
   functional changes. The 411× result concerns normalized deviation for two
   specific edge deletions with deliberately separated clique means.
2. **Do not pool convergence definitions.** Phases 1 and 2 use target RMS.
   Phase 3 uses continuous errors without a hit criterion. Phase 4
   uses spread about the current mean. Both use first entry at or below
   $10^{-6}$, without a persistence test. Misses are blank and right-censored
   at the horizon. Report success count with every conditional mean. For
   example, after ten random clique-graph cuts only 3/10 classical runs hit,
   averaging 472.7 steps among those three. No saved Phase 4 hit ended above
   tolerance, which does not rule out intervening excursions. Equilibrium
   preservation does not imply average preservation.
3. **Separate structure, stability and utility.** The 0.1 normalized rule
   is descriptive. A new node changes the target and a second bridge speeds
   mixing, so a large deviation need not be damage. A disconnected graph can
   reach agreement for equal component means. A miss at bridge weight 0.2
   is finite-horizon delay, not instability. The weight-7 stress case is
   outside the original unweighted family. Bounded neural actions alone
   neither bound cumulative states nor establish convergence.

## Mathematical and implementation checks

- For symmetric nonnegative undirected weights, $f=x^TLx/2$ has gradient
  $Lx$ and a line of minimizers on a connected graph. Symmetry and zero row
  sums select the initial average. Strict decay for every disagreement mode
  requires connectivity and $0<\alpha<2/\lambda_{\max}$. Negative self-weights
  are allowed. At equality a mode can oscillate without growth.
- For $g_i(s)=m_i(s/20)$, $D_{ii}=m_i'(s_i/20)/20$ and $A=I-DL$.
  Parameter blocks are independent. Correction subtracts the zero-input
  parameter derivative but leaves the state derivative at fixed input intact.
  The tangent starts at zero and evolves as $Ay+B\epsilon$. For fixed-size
  graph edits the neural forcing is $-D\Delta Lx$ to first order. The exact
  classical recurrence uses $I-\alpha\hat L$ and forcing $-\alpha\Delta Lx$.
  Signs, scaling, synchronous indexing and the switch before update 26 agree
  with the code and finite-difference tests.
- $Ae=e$ for normalized ones e. With orthonormal disagreement basis Q, the
  block $Q^TAQ$ evolves independently of neutral displacement, but
  $e^TAQ$ can feed the mean. Sampled spectral radii are local baseline
  diagnostics. They do not bound time-varying products. The finite-horizon
  bound $K\|\epsilon\|\sum_{j=0}^{T-1}M^j$ requires uniform induced derivative
  norms along paired segments. A contracting projected bound additionally
  requires a uniform projected norm below one. Neither is certified empirically.
- For a weight change h, $\Delta L=h(e_i-e_j)(e_i-e_j)^T$ has norm $2|h|$.
  Weyl bounds each ordered eigenvalue shift for equal dimensions only. Node
  edits use surviving labels and copied parameters. Targets $(nm+a)/(n+1)$
  and $(nm-b)/(n-1)$ follow by summation, with component means relevant after
  disconnection. Agent 10 is a separate copy of agent 1 initialized at state 2.
- Checked paired seeds, fixed Gaussian directions, common-agent indexing,
  the scaled MLP, trial summaries and the original checkpoint hash against
  both configs. Maximum recorded relative-norm discrepancy was below
  $10^{-14}$. Recomputed all five classical first hits (20 complete, 85 star,
  210 ring, 263 clusters, 818 path), Phase 2 trajectory metrics and first hits
  (50/50 classical, 0/50 neural), and summary means and sample SD from 100,
  1,260 and 1,230 trial rows. Component means and variances reconstruct all
  Phase 4 final global spreads, drifts and target errors. Roundoff-scale
  differences around $10^{-15}$ have no meaningful ranking.

## Verified numerical findings

Original trial CSVs give $1.921147065/0.000521369386=3684.81$ on the path
and $0.764681465/0.00186236545=410.60$ for raw bridge versus redundant removal.
The respective medians of paired ratios are 3,670.95 and 635.09. Small
denominators make the choice of statistic important. Both cuts have norm 2.
Equal initial clique means gave classical final spread $4.53\times10^{-17}$
versus 1 for distinct means.

Two new fits used the same data, schedule and validation rule with independent
initialization and minibatch seeds. Best updates were 2,750 and 3,000.
The same ten evaluation pairs were reused for each checkpoint.

| Training seed | Raw path RMSE | Corrected RMSE | Ratio | Bridge / redundant ratio | Raw mean-motion share |
|---|---:|---:|---:|---:|---:|
| 17 | 1.92115 | 0.0005214 | 3,684.81 | 410.60 | 96.55% |
| 18 | 1.39256 | 0.0006894 | 2,019.83 | 387.21 | 88.05% |
| 19 | 1.27167 | 0.0004728 | 2,689.62 | 377.15 | 91.47% |

Both orderings held in 10/10 pairs per seed. The final column averages
$\sum_t\overline{\Delta x}_t^2/\sum_t\mathrm{mean}_i(\Delta x_{it}^2)$
over trials. One seed-18 trial gave only **18.34%**. Mean motion dominated
on average, not universally. Directly summed paired mean actions matched
paired mean displacement at every step within $1.38\times10^{-14}$ across
both controllers. This verifies accounting, not exclusive causation by
zero-input offsets. Seed 17 averaged 3.29736 absolute extra final drift.

Endpoint log slopes over $10^{-4}$ to $10^{-2}$ ranged from 1.99974 to
2.00099 for parameter trajectory residuals and 1.99964 to 2.00020 for
actions. Bridge-weight residual slopes were 2.00187 for both controllers.
These are local checks. For full deletion raw predicted RMSE was 0.0574
versus 1.0474 measured. Classical exact recurrence errors were below
$9\times10^{-15}$ outside the unstable case.

## Corrections made

Replaced equally spaced numeric categories in the bridge and removal plots
with a descending symmetric-log weight axis (linear below 0.001) and a linear
edge-count axis. Regenerated and inspected both. No simulation correction
was required. All prior trial CSVs and the original checkpoint are unchanged.
Training now accepts a seed and output directory with unchanged defaults.
Additional checkpoints, loss logs and [paired replays](results/audit/validation.csv)
are isolated under results/audit. Run `python -m experiments.audit` with the
saved checkpoints. To reproduce the extra fits, call experiments.train.main
with seeds 18 and 19 and the corresponding results/audit/<seed> Path.
Full suite passed, 17 tests with one PyTorch JIT compatibility warning.

## Minor issues and recommended figures

Inspected all ten PNG renders. State quantities are dimensionless and time is
in updates. Specify units, horizon, ten paired trials and aggregation in each
caption. Only the parameter topology panel shows sample SD. Its bars can
extend below zero and are not confidence limits. Most mean curves have no
uncertainty display. Pair them with SD tables. Use these six figures.

1. [Classical decay](results/baseline.pdf) — label the dotted tolerance and clipped log range.
2. [Neural comparison](results/neural/comparison.pdf) — use full width, identify the $10^{-16}$ floor and separate target from spread.
3. [Parameter response](results/parameters/behavior.pdf) — highlight overlapping curves and different row scales.
4. [Parameter residuals](results/parameters/sensitivity.pdf) — distinguish dashed predictions, state log slopes and note omitted zero.
5. [Bridge weakening](results/topology/bridge.pdf) — explain descending scale and near-overlap of classical and corrected traces.
6. [Graph prediction](results/topology/prediction.pdf) — annotate the full-deletion endpoint and overlapping curves.

## Remaining limitations

Trials vary initial states and directions or random edits together. Reused
pairs and nested cuts are dependent. Do not treat row counts as independent
replicates. Hub and bridge comparisons confound role with policy identity,
direction and incident degree. Graph results cover two small families.
The new fits repeat only two contrasts, with shared training data. Phase 3–4
CSVs store per-trial metrics, so complete time histories require replay.
No population-level thresholds, causal centrality ranking, worst-case
robustness or global neural stability claims are supported. With the scope,
censoring and figure qualifications above, the work is suitable for a
descriptive research exercise.
