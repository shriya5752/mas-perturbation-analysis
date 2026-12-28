"""Batched Phase 2 MLPs. All parameters include a leading trial and agent axis."""
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector


def flatten(models):
    return torch.stack([parameters_to_vector(m.parameters()).detach() for m in models])


def directions(theta, seeds):
    v = torch.stack([torch.randn(theta.shape, dtype=theta.dtype,
                                 generator=torch.Generator().manual_seed(seed))
                     for seed in seeds])
    return v * (theta.norm(dim=-1, keepdim=True) / v.norm(dim=-1, keepdim=True))


def unpack(theta):
    # Phase 2 linear layers in PyTorch parameter order.
    w, b, W, B, out, bias = theta.split([32, 32, 1024, 32, 32, 1], -1)
    return w, b, W.unflatten(-1, (32, 32)), B, out, bias


def forward(params, s):
    """s has shape (trial, agent, sample)."""
    w, b, W, B, out, bias = params
    h = torch.tanh(s[..., None] / 20 * w.unsqueeze(-2) + b.unsqueeze(-2))
    h = torch.tanh(h @ W.transpose(-1, -2) + B.unsqueeze(-2))
    return (h * out.unsqueeze(-2)).sum(-1) + bias


def policy(theta, s, corrected):
    params = unpack(theta)
    y = forward(params, s)
    if corrected:
        y = y - forward(params, torch.zeros_like(s[..., :1]))
    return y


def simulate_batch(theta, L, initial, steps, corrected):
    params = unpack(theta)
    offset = forward(params, torch.zeros_like(initial[..., None])) if corrected else 0
    x = initial
    history = [x]
    for _ in range(steps):
        s = -x @ L.T
        x = x + (forward(params, s[..., None]) - offset).squeeze(-1)
        history.append(x)
    return torch.stack(history, 1)


def parameter_jacobian(theta, s, corrected):
    """One row per agent at one state, omitting identically zero off-agent blocks."""
    p = theta.detach().requires_grad_()
    return torch.autograd.grad(policy(p, s[..., None], corrected).sum(), p)[0]


def linearize(theta, direction, L, path, corrected):
    s = (-path[:, :-1] @ L.T).transpose(1, 2).requires_grad_()
    # Independent scalar samples make the gradient of the sum the diagonal.
    slope = torch.autograd.grad(policy(theta, s, corrected).sum(), s)[0]
    J = torch.eye(len(L), dtype=L.dtype) - slope.transpose(1, 2)[..., None] * L
    # Forward-mode contraction avoids storing a full Jacobian at every time.
    _, forcing = torch.func.jvp(lambda p: policy(p, s.detach(), corrected),
                                (theta,), (direction,))
    return J, forcing.transpose(1, 2)


def tangent(J, forcing):
    dx = torch.zeros_like(forcing[:, 0])
    history = [dx]
    for A, b in zip(J.transpose(0, 1), forcing.transpose(0, 1)):
        dx = (A @ dx[..., None]).squeeze(-1) + b
        history.append(dx)
    return torch.stack(history, 1)


def projected_radii(J):
    n = J.shape[-1]
    Q = np.linalg.qr(np.eye(n)[:, :-1] - np.eye(n)[:, -1:])[0]
    return np.abs(np.linalg.eigvals(Q.T @ J.numpy() @ Q)).max(axis=-1)
