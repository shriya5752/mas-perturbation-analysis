# Perturbation analysis of neural multi-agent consensus

[Report](report/main.pdf) · [Scientific audit](AUDIT.md) · [Neural policies](PHASE2.md) · [Parameters](PHASE3.md) · [Topology](PHASE4.md)

## Reproduce the study

Use a fresh checkout for regeneration. The experiment commands replace their
corresponding output files. The following commands use PowerShell and the
tested Windows CPU environment (Python 3.14.6, PyTorch 2.14.1+cpu).

```powershell
git clone https://github.com/shriya5752/mas-perturbation-analysis.git
Set-Location mas-perturbation-analysis
py -3.14 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pytest -q
```

### Replay with the saved checkpoints

Run from the repository root in the same shell. The seed-17 checkpoint is
`results/neural/policies.pt`. The additional fits are in `results/audit/18`
and `results/audit/19`. The audit uses all three. No training is needed.

```powershell
& $python -m experiments.baseline
& $python -m experiments.instability
& $python -m experiments.evaluate
& $python -m experiments.parameters
& $python -m experiments.parameter_plots
& $python -m experiments.topology
& $python -m experiments.topology_plots
& $python -m experiments.audit
```

Check `results/summary.csv`, the `runs.csv` and `summary.csv` files in
`results/neural`, `results/parameters` and `results/topology`, and
`results/audit/validation.csv`. The report uses ten paired trials per
condition. Ratios divide unrounded sample means. Platform differences can
affect floating-point results.

### Optional retraining

Only in a separate fresh checkout with the environment above, run these
commands **before** the replay sequence. They overwrite the three checkpoints
and loss logs. Then rerun the replay commands and tests in that checkout.

```powershell
& $python -m experiments.train
& $python -c "from pathlib import Path; from experiments.train import main; main(18, Path('results/audit/18')); main(19, Path('results/audit/19'))"
```

### Rebuild the report

The checked-in vector PDFs are sufficient to compile. To regenerate the
illustrations and larger labels from the saved results first, run
`& $python -m report.figures` at the repository root. This does not simulate
or train. With Tectonic 0.15.0 on PATH, compile from the root using
`tectonic --reruns 3 report/main.tex`. Alternatively, from `report/` run
`xelatex main.tex`, `bibtex main`, then `xelatex main.tex` twice.

## Phase 1 — Distributed average consensus

### Model

The graphs are fixed, simple, connected, undirected and unweighted. Nodes have
one real state each. The two clusters are cliques on nodes 0–4 and 5–9 with
one bridge (4, 5). All runs reuse ten standard normal draws from NumPy seed 42.

With L = D − A, each synchronous step is x(t+1) = (I − αL)x(t).
Symmetry and zero row sums preserve the average. The constant mode has gain 1.
On its orthogonal complement the largest absolute gain is
ρ = max over i ≥ 2 of |1 − αλᵢ|, with eigenvalues sorted in ascending order.
Thus 0 < α < 2/λ_max guarantees convergence. Negative gains reverse signs.
This is a spectral stability condition and permits negative self-weights.

### Reading the outputs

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
