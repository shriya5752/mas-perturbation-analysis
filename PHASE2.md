# Phase 2 — Neural imitation of average consensus

From the repository root, run these commands in order.

```powershell
python -m pip install -r requirements-neural.txt
python -m experiments.train
python -m experiments.evaluate
python -m pytest -q
```

Evaluation can also run directly with the saved results/neural/policies.pt.
The checkpoint contains all ten state dictionaries in agent order. Use
src.neural.actions for inference, including its fixed input scaling s/20.
All training and inference use CPU float64. The training seed is 17.

## Design

For each topology and standard deviation 0.01, 0.25, 1 or 1.5, draw independent
zero-mean Gaussian state vectors. Compute s = −Lx and retain each agent's own
column. Each policy sees 10,240 training examples (seed 101), 2,560 validation
examples (102) and 2,560 independent test examples (103). These are snapshots,
not a distribution fitted to the evaluation trajectories. Scaling the input
reduces saturation of the first Tanh layer. The teacher uses unscaled s.

Each agent owns a biased 1–32–32–1 MLP with two Tanh activations and linear
output. Adam minimizes the sum of the ten per-agent mean squared errors against
0.15s, using 128 rows per update. Parameters and Adam moments are separate.
Learning rates are 0.003 for 2,000 updates, 0.0003 for 700 and 0.00003 for 300.
Every 50 steps, evaluate the full splits and retain the lowest mean validation
MSE across agents. No output correction or constraint forces average preservation.

## Reading results/neural

- loss.csv gives aggregate and per-agent MSE. training.pdf/png plots the means.
- agents.csv gives zero-input actions and independent snapshot test RMSE.
- Each graph folder has classical and neural CSVs for seeds 1000–1009.
  Both use identical standard normal initial states and 1,000 synchronous steps.
  Columns contain time, ten states, the four Phase 1 metrics and agent RMS
  distance to the paired classical state.
- runs.csv records final errors, maximum absolute drift, first target RMS
  at or below 1e-6 (blank if missed), trajectory RMSE over all agents and
  1,001 times, action RMSE against the teacher on the controller's own states
  over 1,000 updates, and signed mean change per step from 900 to 1,000.
- summary.csv reports means and sample SD across initial states. First-hit
  statistics include only successes. comparison.pdf/png shows seed means,
  with a display floor of 1e-16 and a dotted target threshold.

## Interpretation

The best checkpoint was update 2,850. All ten zero-input actions differ and
their mean is 1.8331e-5. From any constant state, the very next update changes
the mean and creates disagreement. Across all graphs the observed late mean
velocity was about +1.8464e-5 per step. Final target RMS squared equals final
disagreement squared plus absolute drift squared for each run. This explains
why even the complete graph misses the target despite small disagreement.

The 50 paired runs vary only initial states. They do not estimate uncertainty
across training seeds. There is no general stability guarantee for these MLPs.
No parameter or topology perturbations are part of this experiment.
