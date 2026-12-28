import numpy as np
import pytest

from src.consensus import convergence_time, metrics, simulate
from src.graphs import graphs, matrices, spectrum


@pytest.mark.parametrize("name", graphs())
def test_baseline(name):
    A, D, L = matrices(graphs()[name])
    np.testing.assert_array_equal(A, A.T)
    np.testing.assert_array_equal(D, np.diag(A.sum(axis=1)))
    np.testing.assert_array_equal(L, D - A)
    np.testing.assert_array_equal(L.sum(axis=1), 0)
    values, vectors = np.linalg.eigh(L)
    assert abs(values[0]) < 1e-12
    gap, largest, rho = spectrum(L, 0.15)
    assert gap > 0 and 0.15 < 2 / largest and rho < 1

    x = np.random.default_rng(42).normal(size=10)
    states = simulate(L, x, 0.15, 1000)
    data = metrics(L, states)
    assert max(data["mean_error"]) < 1e-12
    np.testing.assert_allclose(states[-1], x.mean(), atol=1e-6, rtol=0)
    assert convergence_time(data["target_rms"]) is not None
    assert data["objective"][0] == pytest.approx(0.5 * x @ L @ x)
    i = 1 + np.argmax(abs(1 - 0.15 * values[1:]))
    mode = simulate(L, vectors[:, i], 0.15, 8)
    assert np.linalg.norm(mode[-1]) == pytest.approx(rho**8)


def test_synchronous():
    L = matrices(graphs(4)["Path"])[2]
    states = simulate(L, [4, 0, 0, 0], 0.25, 1)
    np.testing.assert_array_equal(states, [[4, 0, 0, 0], [3, 1, 0, 0]])


def test_unstable_complete():
    L = matrices(graphs()["Complete"])[2]
    states = simulate(L, np.arange(10), 0.22, 20)
    error = metrics(L, states)["target_rms"]
    np.testing.assert_allclose(error, error[0] * 1.2**np.arange(21))
    assert convergence_time(error) is None


def test_first_hit():
    assert convergence_time(np.array([2., 1., 0.]), 1.) == 1
