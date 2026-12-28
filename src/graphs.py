import networkx as nx
import numpy as np


def graphs(n=10):
    if n < 4:
        raise ValueError("Two clusters need at least four agents")
    k = n // 2
    clusters = nx.disjoint_union(nx.complete_graph(k), nx.complete_graph(n - k))
    clusters.add_edge(k - 1, k)
    return {
        "Ring": nx.cycle_graph(n),
        "Path": nx.path_graph(n),
        "Star": nx.star_graph(n - 1),
        "Complete": nx.complete_graph(n),
        "Two clusters": clusters,
    }


def matrices(graph):
    """Return A, D, L in sorted node order, ignoring edge weights."""
    A = nx.to_numpy_array(graph, nodelist=sorted(graph), weight=None)
    D = np.diag(A.sum(axis=1))
    return A, D, D - A


def spectrum(L, alpha):
    """Algebraic connectivity, largest eigenvalue and worst disagreement gain."""
    values = np.linalg.eigvalsh(L)
    return values[1], values[-1], np.max(np.abs(1 - alpha * values[1:]))
