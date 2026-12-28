import numpy as np


def simulate(L, x0, alpha, steps):
    """Rows are states at t=0 through t=steps, including unstable runs."""
    W = np.eye(len(L)) - alpha * L
    states = np.empty((steps + 1, len(L)))
    states[0] = x0
    for t in range(steps):
        states[t + 1] = W @ states[t]
    return states


def metrics(L, states):
    mean = states.mean(axis=1)
    centered = states - mean[:, None]
    return {
        "rms_disagreement": np.sqrt(np.mean(centered**2, axis=1)),
        "target_rms": np.sqrt(np.mean((states - mean[0])**2, axis=1)),
        "mean_error": np.abs(mean - mean[0]),
        "objective": 0.5 * np.sum(centered * (centered @ L), axis=1),
    }


def convergence_time(target_rms, tolerance=1e-6):
    hits = np.flatnonzero(target_rms <= tolerance)
    return int(hits[0]) if hits.size else None
