"""3. Weighted random-walk operator with a separate self channel."""

import numpy as np


def shuffle(graph, seed):
    rng = np.random.default_rng(seed)
    result = []
    for matrix in graph:
        order = rng.permutation(len(matrix))
        while (order == np.arange(len(matrix))).any():
            order = rng.permutation(len(matrix))
        result.append(matrix[np.ix_(order, order)])
    return np.stack(result)


def normalize(graph):
    degree = graph.sum(-1, keepdims=True)
    p = graph / np.where(degree > 0, degree, 1.0)
    return np.where(degree > 0, p, np.eye(graph.shape[-1]))


def operator(graph, kind, seed, depth=1):
    if kind == "identity":
        return np.broadcast_to(np.eye(graph.shape[-1]), graph.shape)
    if kind == "shuffled":
        graph = shuffle(graph, seed)
    elif kind != "real":
        raise ValueError(f"Unknown graph setting {kind}")
    return np.linalg.matrix_power(normalize(graph), depth)
