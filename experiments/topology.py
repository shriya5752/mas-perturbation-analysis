import csv
import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from experiments.parameters import CHECKPOINT, SEEDS
from src.graphs import graphs
from src.neural import policies
from src.sensitivity import flatten
from src.topology import ALPHA, derivatives, lap, parameters, predict, simulate

OUT = Path("results/topology")
WEIGHTS = [1, .9999, .999, .99, .5, .2, .1, .05, .01, .001, 0]
MODES = ["classical", "raw", "corrected"]
STEPS = 1000


def cases(name, g, seed):
    rng = np.random.default_rng(seed)
    def edit(remove=(), add=(), delete=None):
        h = g.copy()
        h.remove_edges_from(remove)
        h.add_weighted_edges_from(add)
        if delete is not None:
            h.remove_node(delete)
        return h

    yield "control", g, 0
    edges = sorted(g.edges())
    rng.shuffle(edges)
    for k in [1, 2, 3, 5, 10, 15, 20, 21]:
        if k <= len(edges):
            yield f"random_cut_{k}", edit(edges[:k]), 0
    missing = sorted(nx.non_edges(g))
    if missing:
        i, j = missing[rng.integers(len(missing))]
        yield "random_add", edit(add=[(i, j, 1)]), 0
    yield "random_node", edit(delete=int(rng.integers(10))), 0
    yield "new_leaf", edit(add=[(10, int(rng.integers(10)), 1)]), 0
    if name == "Two clusters":
        for w in WEIGHTS:
            add = [(4, 5, w)] if w else []
            yield f"bridge_{w}", edit([(4, 5)], add), 0
        yield "redundant", edit([(0, 1)]), 0
        yield "second_bridge", edit(add=[(0, 9, 1)]), 0
        yield "mid_cut", edit([(4, 5)]), 25
        yield "articulation", edit(delete=4), 0
        yield "interior", edit(delete=1), 0
        yield "new_connector", edit(add=[(10, 0, 1), (10, 9, 1)]), 0
    if name == "Star":
        yield "hub", edit(delete=0), 0
        yield "leaf", edit(delete=1), 0
        yield "heavy_edge", edit(add=[(1, 2, 7)]), 0


def rms(x):
    return np.sqrt(np.mean(x*x))


def describe(g, h):
    L = lap(h)
    eig = np.linalg.eigvalsh(L)
    comp = nx.number_connected_components(h)
    edges = {tuple(sorted(e)) for e in list(g.edges)+list(h.edges)}
    changed = [(*e, h.edges[e].get("weight", 1) if h.has_edge(*e) else 0)
               for e in sorted(edges) if not g.has_edge(*e) or not h.has_edge(*e)
               or h.edges[e].get("weight", 1) != 1]
    fixed = set(g) == set(h)
    norm = np.linalg.norm(L-lap(g), 2) if fixed else None
    if fixed:
        assert abs(eig-np.linalg.eigvalsh(lap(g))).max() <= norm+1e-12
    return dict(edges=len(changed), fraction=len(changed)/g.number_of_edges(),
                nodes=len(set(g)^set(h)), norm=norm, gap=eig[1] if comp == 1 else 0.,
                largest=eig[-1], components=comp, rho=max(abs(1-ALPHA*eig[1:])),
                disconnected=int(comp > 1), unstable=int(ALPHA*eig[-1] >= 2),
                edits=json.dumps(changed), ids=json.dumps(sorted(h)))


def run_group(name, g, initial, specs, mode, ref, slopes, base, steps):
    L = lap(g)
    # Group by switch time and dimension. Evaluate different identities separately.
    groups = {}
    for i, label, h, switch in specs:
        groups.setdefault((tuple(sorted(h)), switch), []).append((i, label, h))
    for (ids, switch), items in groups.items():
        ix = [i for i, _, _ in items]
        x = np.column_stack([initial[ix, j] if j < 10 else np.full(len(ix), 2.)
                             for j in ids])
        mats = np.stack([lap(h) for _, _, h in items])
        paths = simulate(parameters(base, ids), mats, x, steps, mode, switch, L)
        same = ids == tuple(range(10))
        if same:
            pred = predict(L, mats, ref[ix], slopes[ix], mode == "classical", switch)
        for k, (i, label, h) in enumerate(items):
            path = paths[k]
            common = sorted(set(ids) & set(g))
            actual = path[:, [ids.index(j) for j in common]] - ref[i][:, common]
            scale = initial[i, common].std()
            d = path.std(1)
            hit = np.flatnonzero(d[switch:] <= 1e-6)
            key = dict(graph=name, case=label, mode=mode, seed=SEEDS[i], switch=switch)
            components = []
            for c in sorted(nx.connected_components(h), key=min):
                block = path[:, [ids.index(j) for j in sorted(c)]]
                components.append(dict(**key, members=json.dumps(sorted(c)),
                    start_mean=block[switch].mean(), final_mean=block[-1].mean(),
                    final_d=block[-1].std(), drift=abs(block[-1].mean()-block[switch].mean())))
            error = rms(actual-pred[k]) if same else None
            if same and mode == "classical":
                assert error < 1e-10 * max(1, rms(actual))
            normalized = rms(actual)/scale
            row = dict(**key, **describe(g, h), initial_mean=path[0].mean(),
                       final_d=d[-1], max_d=d.max(), drift=abs(path[-1].mean()-path[0].mean()),
                       target=rms(path[-1]-path[0].mean()), trajectory=rms(actual),
                       normalized=normalized, drastic=int(normalized >= .1),
                       hit=int(hit[0]+switch) if len(hit) else None,
                       success=int(len(hit)>0), within=max(c["final_d"] for c in components),
                       prediction=rms(pred[k]) if same else None, error=error)
            yield row, components


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    models = policies()
    models.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    base = flatten(models)
    init = np.stack([np.random.default_rng(s).normal(size=10) for s in SEEDS])
    config = dict(seeds=SEEDS, graph_seeds=[s+2000 for s in SEEDS], weights=WEIGHTS,
                  steps=STEPS, heavy_steps=40, alpha=ALPHA, new_state=2, clone=1,
                  tolerance=1e-6, threshold=.1, sha256=digest)
    (OUT/"config.json").write_text(json.dumps(config, indent=2))
    rows, components = [], []
    for name, graph, kind in [("Two clusters", graphs()["Two clusters"], "split"),
                              ("Star", graphs()["Star"], "normal"),
                              ("Two clusters", graphs()["Two clusters"], "equal"),
                              ("Star", graphs()["Star"], "heavy")]:
        x = init.copy()
        if kind in ("split", "equal"):
            for a, sign in [(0, -1), (5, 1)]:
                z = x[:, a:a+5]
                z -= z.mean(1, keepdims=True)
                if kind == "split":
                    z += sign
        specs = []
        for i, seed in enumerate(SEEDS):
            for label, h, switch in cases(name, graph, seed+2000):
                if kind == "equal" and label != "bridge_0":
                    continue
                if (kind == "heavy") != (label == "heavy_edge"):
                    continue
                specs.append((i, "equal_cut" if kind == "equal" else label, h, switch))
        steps = 40 if kind == "heavy" else STEPS
        for mode in MODES:
            print(kind, mode, flush=True)
            ref = simulate(base, lap(graph), x, steps, mode)
            slopes = derivatives(base, lap(graph), ref, mode)
            for row, blocks in run_group(name, graph, x, specs, mode, ref, slopes, base, steps):
                rows.append(row)
                components.extend(blocks)
    for stem, data in [("runs", rows), ("components", components)]:
        with (OUT/f"{stem}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == digest
    print(len(rows), "runs")


if __name__ == "__main__":
    main()
