import numpy as np
import torch
from torch import nn


def policies(n=10):
    return nn.ModuleList([
        nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32),
                      nn.Tanh(), nn.Linear(32, 1))
        for _ in range(n)
    ]).double()


def actions(models, signals):
    """Batch rows are independent environments, columns are agents."""
    return torch.cat([model(signals[:, i:i+1] / 20.0)
                      for i, model in enumerate(models)], dim=1)


@torch.no_grad()
def rollout(models, L, initial, steps):
    """Return (batch, time, agent) trajectories."""
    models.eval()
    x = torch.as_tensor(initial, dtype=torch.float64)
    lap = torch.as_tensor(L, dtype=torch.float64)
    history = [x]
    for _ in range(steps):
        x = x + actions(models, -x @ lap.T)
        history.append(x)
    return torch.stack(history, dim=1).numpy()
