import numpy as np
import torch

from experiments.parameters import CHECKPOINT
from src.graphs import graphs
from src.neural import policies
from src.sensitivity import flatten, simulate_batch
from src.topology import derivatives, edge_delta, lap, parameters, predict, simulate


def setup_data():
    models = policies()
    models.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    return flatten(models), np.random.default_rng(12).normal(size=(2, 10))


def test_rank_one_and_weyl():
    g = graphs()["Two clusters"]
    L = lap(g)
    for i, j, w in [(4, 5, -1), (0, 9, 1)]:
        h = g.copy()
        if w < 0:
            h.remove_edge(i, j)
        else:
            h.add_edge(i, j)
        delta = edge_delta(10, i, j, w)
        np.testing.assert_allclose(lap(h)-L, delta)
        assert np.linalg.matrix_rank(delta) == 1
        assert np.isclose(np.linalg.norm(delta, 2), 2)
        assert abs(np.linalg.eigvalsh(lap(h))-np.linalg.eigvalsh(L)).max() <= 2+1e-12


def test_identity_and_dimensions():
    p, x = setup_data()
    for deleted in (True, False):
        g = graphs()["Star"]
        if deleted:
            g.remove_node(4)
        else:
            g.add_edge(10, 0)
        ids = sorted(g)
        q = parameters(p, ids)
        for j, i in enumerate(ids):
            torch.testing.assert_close(q[j], p[i if i < 10 else 1])
        start = x[:, ids] if deleted else np.column_stack([x, [2., 2.]])
        path = simulate(q, lap(g), start, 3, "raw")
        assert path.shape == (2, 4, len(g))
        if not deleted:
            q[-1, 0] += 1
            torch.testing.assert_close(q[1], p[1])


def test_graph_derivative_and_zero():
    p, x = setup_data()
    L = lap(graphs()["Two clusters"])
    E = edge_delta(10, 4, 5, 1.)
    for mode in ["classical", "raw", "corrected"]:
        def run(w):
            return simulate(p, L+w*E, x, 30, mode)
        path = run(0)
        if mode != "classical":
            other = simulate_batch(p.expand(2,-1,-1), torch.tensor(L), torch.tensor(x),
                                   30, mode == "corrected")
            np.testing.assert_allclose(path, other, atol=1e-12)
        slopes = derivatives(p, L, path, mode)
        np.testing.assert_array_equal(predict(L, L, path, slopes, False), 0)
        if mode == "classical":
            np.testing.assert_allclose(predict(L, L-E, path, slopes, True),
                                       run(-1)-path, atol=1e-12)
        h = 1e-5
        fd = (run(h)-run(-h))/(2*h)
        np.testing.assert_allclose(predict(L, L+E, path, slopes, False), fd, atol=1e-8)
