import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.graphs import graphs, matrices
from src.neural import policies
from src.sensitivity import (directions, flatten, linearize, parameter_jacobian,
                             projected_radii, simulate_batch, tangent)

OUT = Path("results/parameters")
CHECKPOINT = Path("results/neural/policies.pt")
R = [0., .0001, .001, .01, .05, .1, .2]
STEPS = 1000
SEEDS = list(range(1000, 1010))
NOISE = list(range(2000, 2010))
ROLES = {"Star": {"hub": 0, "leaf": 1},
         "Two clusters": {"bridge": 4, "interior": 1}}


def rms(x):
    return np.sqrt(np.mean(x**2, axis=-1))


def measure(path, ref, prediction):
    change = path - ref
    centered = path - path.mean(-1, keepdims=True)
    d = rms(centered)
    drift = change.mean(-1)
    err = change - prediction
    return dict(action=rms(change[:, 1]), action_linear=rms(prediction[:, 1]),
                action_error=rms(err[:, 1]), trajectory=rms(rms(change)),
                linear=rms(rms(prediction)), taylor=rms(rms(err)),
                projected=rms(rms(change - drift[..., None])),
                projected_error=rms(rms(err - err.mean(-1, keepdims=True))),
                final_d=d[:, -1], max_d=d.max(-1), extra_drift=abs(drift[:, -1]),
                target=rms(path[:, -1] - path[:, 0].mean(-1, keepdims=True)))


def experiment(name, L, theta, v, x, corrected):
    controller = "corrected" if corrected else "raw"
    ref = simulate_batch(theta, L, x, STEPS, corrected)
    J, b = linearize(theta, v, L, ref, corrected)
    direct = parameter_jacobian(theta, -x @ L.T, corrected)
    torch.testing.assert_close((direct * v).sum(-1), b[:, 0])
    rho = projected_radii(J)
    for role, agent in {"all": None, **ROLES.get(name, {})}.items():
        mask = torch.ones(10) if agent is None else torch.eye(10)[agent]
        direction = v * mask[None, :, None]
        dx = tangent(J, b * mask)
        magnitudes = torch.tensor(R, dtype=x.dtype)
        perturbed = theta + magnitudes[:, None, None, None] * direction
        paths = simulate_batch(perturbed.flatten(0, 1), L, x.repeat(len(R), 1),
                               STEPS, corrected).unflatten(0, (len(R), len(x)))
        torch.testing.assert_close(paths[0], ref)
        assert torch.isfinite(paths).all()
        for r, p, path in zip(R, perturbed, paths):
            values = measure(path.numpy(), ref.numpy(), (r * dx).numpy())
            ratio = (p-theta).norm(dim=-1) / theta.norm(dim=-1)
            for i, seed in enumerate(SEEDS):
                yield dict(graph=name, controller=controller, role=role, r=r,
                           seed=seed, noise=NOISE[i], relative=ratio[i].max().item(),
                           rho_initial=rho[i, 0], rho_last=rho[i, -1],
                           rho_peak=rho[i].max(), **{k: a[i] for k, a in values.items()})


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    models = policies()
    models.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    base = flatten(models)
    v = directions(base, NOISE)
    theta = base.expand_as(v).clone()
    x = torch.tensor(np.stack([np.random.default_rng(s).normal(size=10) for s in SEEDS]))
    config = dict(initial=SEEDS, directions=NOISE, magnitudes=R, steps=STEPS,
                  roles=ROLES, sha256=digest, torch=torch.__version__, numpy=np.__version__)
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    with (OUT / "runs.csv").open("w", newline="") as file:
        writer = None
        for name, graph in graphs().items():
            for corrected in (False, True):
                print(name, corrected, flush=True)
                for row in experiment(name, torch.tensor(matrices(graph)[2]), theta, v, x, corrected):
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                file.flush()
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == digest


if __name__ == "__main__":
    main()
