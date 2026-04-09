"""Statistical testing utilities. Numpy only."""

from __future__ import annotations
import logging
from typing import Dict, List
import numpy as np

from sqr_fingerprint.core.types import GraphFingerprint
from sqr_fingerprint.utils.graph import Graph, gnm_random_graph

logger = logging.getLogger(__name__)


def permutation_test(fps_a: List[GraphFingerprint], fps_b: List[GraphFingerprint],
                     n_permutations: int = 1000, seed: int = 42) -> Dict[str, float]:
    rng = np.random.RandomState(seed)
    X_a = np.array([fp.to_feature_vector() for fp in fps_a])
    X_b = np.array([fp.to_feature_vector() for fp in fps_b])
    n_a, n_b = len(X_a), len(X_b)
    combined = np.vstack([X_a, X_b])
    n_total = n_a + n_b
    observed = float(np.linalg.norm(np.mean(X_a, axis=0) - np.mean(X_b, axis=0)))
    pooled_std = np.sqrt(((n_a-1)*np.var(X_a,axis=0)+(n_b-1)*np.var(X_b,axis=0))/(n_total-2))
    pstd_norm = np.linalg.norm(pooled_std)
    effect_size = observed / pstd_norm if pstd_norm > 0 else 0.0

    null_stats = np.zeros(n_permutations)
    for p in range(n_permutations):
        idx = rng.permutation(n_total)
        null_stats[p] = np.linalg.norm(np.mean(combined[idx[:n_a]], axis=0) - np.mean(combined[idx[n_a:]], axis=0))
    p_value = float(np.mean(null_stats >= observed))
    return {"p_value": p_value, "observed_statistic": observed, "effect_size": effect_size,
            "significant_at_001": p_value < 0.01, "significant_at_005": p_value < 0.05,
            "n_permutations": n_permutations, "n_group_a": n_a, "n_group_b": n_b}


def generate_er_controls(n_vertices: int, n_edges: int, k: int = 100, seed: int = 42) -> List[Graph]:
    graphs = []
    attempts = 0
    while len(graphs) < k and attempts < k * 20:
        g = gnm_random_graph(n_vertices, n_edges, seed=seed + attempts)
        if g.is_connected():
            graphs.append(g)
        attempts += 1
    return graphs


def graph_invariants(graph: Graph) -> Dict[str, float]:
    n = graph.number_of_nodes()
    m = graph.number_of_edges()
    inv = {"num_vertices": n, "num_edges": m, "density": graph.density(),
           "is_connected": graph.is_connected()}
    if n == 0:
        return inv
    degrees = [d for _, d in graph.degree()]
    inv["degree_mean"] = float(np.mean(degrees))
    inv["degree_std"] = float(np.std(degrees))
    inv["clustering_coefficient"] = graph.clustering_coefficient()
    if n > 1:
        L = graph.laplacian_matrix()
        lap_eigs = np.sort(np.linalg.eigvalsh(L))
        inv["algebraic_connectivity"] = float(lap_eigs[1])
        inv["laplacian_energy"] = float(np.sum(np.abs(lap_eigs)))
    if graph.is_connected():
        inv["diameter"] = graph.diameter()
    return inv


def spectral_distance_matrix(fingerprints: List[GraphFingerprint]) -> np.ndarray:
    from sqr_fingerprint.core.spectrum import SpectralAnalyzer
    analyzer = SpectralAnalyzer()
    n = len(fingerprints)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = analyzer.jensen_shannon_divergence(
                fingerprints[i].primary_features, fingerprints[j].primary_features)
            D[i, j] = D[j, i] = d
    return D
