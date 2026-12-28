"""Weighted graph dynamics. State columns follow sorted persistent node IDs."""
import networkx as nx
import numpy as np
import torch

from src.sensitivity import forward, unpack

ALPHA = .15


def lap(g):
    a = nx.to_numpy_array(g, nodelist=sorted(g), weight="weight")
    return np.diag(a.sum(1)) - a


def edge_delta(n, i, j, change):
    b = np.eye(n)[i] - np.eye(n)[j]
    return change * np.outer(b, b)


def parameters(base, ids):
    # Advanced indexing copies each row. New ID 10 clones agent 1.
    return base[[1 if i == 10 else i for i in ids]].clone()


def simulate(p, matrices, initial, steps, mode, switch=0, original=None):
    """One graph per batch row, shared node identities. Switch before update k."""
    x = torch.as_tensor(initial)
    L = torch.as_tensor(matrices)
    old = torch.as_tensor(original) if switch else None
    params = unpack(p)
    offset = forward(params, torch.zeros_like(x.T)) if mode == "corrected" else 0
    history = [x]
    for t in range(steps):
        active = old if t < switch else L
        s = -(active @ x.unsqueeze(-1)).squeeze(-1)
        u = ALPHA*s if mode == "classical" else (forward(params, s.T) - offset).T
        x = x + u
        history.append(x)
    return torch.stack(history, 1).numpy()


def derivatives(p, L, ref, mode):
    """Differentiate independent scalar outputs including the 1/20 scaling."""
    if mode == "classical":
        return np.full_like(ref[:, :-1], ALPHA)
    s = torch.tensor((-ref[:, :-1] @ L.T).reshape(-1, len(L)).T, requires_grad=True)
    grad = torch.autograd.grad(forward(unpack(p), s).sum(), s)[0]
    return grad.T.reshape(ref[:, :-1].shape).numpy()


def predict(L, modified, ref, slopes, classical, switch=0):
    """Exact classical change or first-order neural change on fixed node sets."""
    delta = np.zeros_like(ref)
    change = modified - L
    propagation = modified if classical else L
    for t in range(switch, ref.shape[1]-1):
        dx = delta[:, t]
        ds = (propagation @ dx[..., None] + change @ ref[:, t, :, None])[..., 0]
        delta[:, t+1] = dx - slopes[:, t]*ds
    return delta
