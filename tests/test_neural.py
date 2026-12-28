import numpy as np
import torch

from src.consensus import convergence_time, metrics
from src.graphs import graphs, matrices
from src.neural import actions, policies, rollout


def test_independent():
    models = policies()
    params = [p.data_ptr() for model in models for p in model.parameters()]
    assert len(set(params)) == 60
    assert len({m[0].weight.detach().numpy().tobytes() for m in models}) == 10


def test_synchronous_and_deterministic():
    L = matrices(graphs()["Path"])[2]
    models = policies()
    x = np.arange(20.).reshape(2, 10)
    paths = rollout(models, L, x, 5)
    np.testing.assert_array_equal(paths, rollout(models, L, x, 5))
    s = torch.tensor(-x @ L.T)
    expected = np.column_stack([m(s[:, i:i+1] / 20).detach().numpy()
                                for i, m in enumerate(models)])
    np.testing.assert_allclose(paths[:, 1], x + expected)
    assert actions(models, s).shape == (2, 10)


def test_drift_and_disagreement():
    L = np.array([[1., -1.], [-1., 1.]])
    m = metrics(L, np.array([[0., 2.], [2., 2.], [1., 1.]]))
    np.testing.assert_allclose(m["rms_disagreement"], [1, 0, 0])
    np.testing.assert_allclose(m["mean_error"], [0, 1, 0])
    np.testing.assert_allclose(m["target_rms"], [1, 1, 0])
    assert convergence_time(m["target_rms"]) == 2
