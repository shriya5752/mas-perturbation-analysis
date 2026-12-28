# Phase 1 — Distributed average consensus

Run from the repository root in a Python environment with the listed dependencies.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiments.baseline
python -m experiments.instability
```

## Model

The graphs are fixed, simple, connected, undirected and unweighted. Nodes have
one real state each. The two clusters are cliques on nodes 0–4 and 5–9 with
one bridge (4, 5). All runs reuse ten standard normal draws from NumPy seed 42.

With L = D − A, each synchronous step is x(t+1) = (I − αL)x(t).
Symmetry and zero row sums preserve the average. The constant mode has gain 1.
On its orthogonal complement the largest absolute gain is
ρ = max over i ≥ 2 of |1 − αλᵢ|, with eigenvalues sorted in ascending order.
Thus 0 < α < 2/λ_max guarantees convergence. Negative gains reverse signs.
This is a spectral stability condition and permits negative self-weights.

## Reading the outputs

Each trajectory CSV in results includes step zero, four metrics and the agent
states x0 through x9 in node order. For current mean m and initial mean b,

- rms_disagreement is the root mean square of xᵢ − m.
- target_rms is the root mean square of xᵢ − b.
- mean_error is |m − b|.
- objective is half the sum of squared differences over unordered edges.
  Centering before evaluating the quadratic form reduces numerical cancellation
  and leaves its mathematical value unchanged because L annihilates constants.

summary.csv reports spectral predictions and measured outcomes for α = 0.15
over 1,000 updates. The first step with target_rms ≤ 1e-6 is recorded, with
a blank for no hit. The baseline plots use fixed logarithmic limits to focus
on decay above numerical noise. Full values remain in the CSVs.

The separate complete_alpha_* files compare 40 updates at α = 0.15 and 0.22.
For the complete graph all nine disagreement eigenvalues equal 10, so RMS
disagreement scales by exactly 0.5 or 1.2 per step in exact arithmetic.
Both experiments save vector PDF and 350 dpi PNG figures.
