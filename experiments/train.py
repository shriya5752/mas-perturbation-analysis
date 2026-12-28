from pathlib import Path

import numpy as np
import torch

from src.graphs import graphs, matrices
from src.neural import actions, policies

OUT = Path("results/neural")
ALPHA = 0.15


def samples(seed, count):
    rng = np.random.default_rng(seed)
    blocks = []
    for graph in graphs().values():
        L = matrices(graph)[2]
        for scale in (0.01, 0.25, 1.0, 1.5):
            x = rng.normal(0, scale, (count, len(L)))
            blocks.append(-x @ L.T)
    return torch.from_numpy(np.vstack(blocks))


def main(seed=17, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    models = policies()
    train, valid = samples(101, 512), samples(102, 128)
    print("Training range", train.min().item(), train.max().item())
    optimizer = torch.optim.Adam(models.parameters(), lr=0.003)
    history = []
    best = float("inf")

    def loss(s):
        return (actions(models, s) - ALPHA * s).square().mean(dim=0)

    for step in range(3001):
        if step % 50 == 0:
            with torch.no_grad():
                tr, va = loss(train), loss(valid)
                history.append([step, tr.mean().item(), va.mean().item(),
                                *tr.tolist(), *va.tolist()])
                if va.mean().item() < best:
                    best = va.mean().item()
                    torch.save(models.state_dict(), out / "policies.pt")
        if step == 3000:
            break
        if step in (2000, 2700):
            optimizer.param_groups[0]["lr"] *= 0.1
        batch = train[torch.randint(len(train), (128,))]
        optimizer.zero_grad()
        loss(batch).sum().backward()
        optimizer.step()

    headers = [f"{split}_{i}" for split in ("train", "valid") for i in range(10)]
    np.savetxt(out / "loss.csv", history, delimiter=",", comments="",
               header="step,train,valid," + ",".join(headers))
    print("Best step, training and validation MSE", min(history, key=lambda r: r[2])[:3])


if __name__ == "__main__":
    main()
