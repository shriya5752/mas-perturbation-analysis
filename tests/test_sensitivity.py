import numpy as np
import torch

from experiments.parameters import CHECKPOINT
from src.graphs import graphs, matrices
from src.neural import policies, rollout
from src.sensitivity import (directions, flatten, linearize, parameter_jacobian,
                             policy, projected_radii, simulate_batch, tangent)


def setup_case():
    models = policies()
    models.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    p = flatten(models)
    L = torch.tensor(matrices(graphs()["Ring"])[2])
    x = torch.linspace(-1, 1, 10, dtype=torch.double)[None]
    return models, p[None], directions(p, [2000]), L, x


def test_norm_and_checkpoint():
    original = CHECKPOINT.read_bytes()
    models, p, v, L, x = setup_case()
    for r in [0., .0001, .2]:
        q = p + r * v
        torch.testing.assert_close((q-p).norm(dim=-1), r*p.norm(dim=-1))
        simulate_batch(q, L, x, 10, False)
    torch.testing.assert_close(flatten(models), p[0])
    assert original == CHECKPOINT.read_bytes()
    batch = p.expand(2, -1, -1).clone()
    paths = simulate_batch(batch, L, x.repeat(2, 1), 3, False)
    linearize(batch, v.repeat(2, 1, 1), L, paths, False)


def test_zero_and_equilibrium():
    models, p, v, L, x = setup_case()
    np.testing.assert_allclose(simulate_batch(p+0*v, L, x, 50, False),
                               rollout(models, L.numpy(), x.numpy(), 50), atol=1e-13)
    ones = torch.ones_like(x)
    assert torch.equal(simulate_batch(p+.2*v, L, ones, 10, True)[:, -1], ones)


def test_derivatives_and_taylor():
    _, p, v, L, x = setup_case()
    h = 1e-5
    for corrected in (False, True):
        def run(q, state=x):
            return simulate_batch(q, L, state, 20, corrected)
        ref = run(p)
        J, b = linearize(p, v, L, ref, corrected)
        s = -x @ L.T
        jac = parameter_jacobian(p, s, corrected)
        fd = (policy(p+h*v, s[..., None], corrected)
              - policy(p-h*v, s[..., None], corrected)).squeeze(-1)/(2*h)
        torch.testing.assert_close((jac*v).sum(-1), fd, atol=1e-8, rtol=1e-6)
        torch.testing.assert_close(b[:, 0], fd, atol=1e-8, rtol=1e-6)
        for e in torch.eye(10, dtype=x.dtype):
            fd = (run(p, x+h*e)[:, 1] - run(p, x-h*e)[:, 1])/(2*h)
            torch.testing.assert_close(J[:, 0] @ e, fd, atol=1e-8, rtol=1e-6)
        assert projected_radii(J).max() < 1
        dx = tangent(J, b)
        torch.testing.assert_close((run(p+h*v)-run(p-h*v))/(2*h), dx,
                                   atol=1e-7, rtol=1e-5)
        errors = [(run(p+r*v)-ref-r*dx).norm() for r in (1e-4, 2e-4)]
        assert 3.8 < errors[1]/errors[0] < 4.2
