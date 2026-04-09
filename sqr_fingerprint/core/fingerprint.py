"""SQR Fingerprint Engine. Numpy + internal graph lib only."""

from __future__ import annotations
import logging
import time
from typing import Dict, List, Optional
import numpy as np

from sqr_fingerprint.core.types import (
    GraphFingerprint, SpectralFeatures, HamiltonianParams, FingerprintConfig,
)
from sqr_fingerprint.core.hamiltonian import HamiltonianBuilder
from sqr_fingerprint.core.spectrum import SpectralAnalyzer
from sqr_fingerprint.utils.graph import Graph

logger = logging.getLogger(__name__)


class FingerprintEngine:
    def __init__(self, config: Optional[FingerprintConfig] = None) -> None:
        self.config = config or FingerprintConfig()
        self.builder = HamiltonianBuilder()
        self.analyzer = SpectralAnalyzer(
            beta=self.config.beta,
            num_moments=self.config.num_spectral_moments,
            dos_bins=self.config.dos_bins,
        )

    def fingerprint(self, graph: Graph, graph_id: str = "unnamed",
                    params_override: Optional[List[HamiltonianParams]] = None) -> GraphFingerprint:
        t0 = time.perf_counter()
        param_grid = params_override or self.config.param_grid
        n_v = graph.number_of_nodes()
        n_e = graph.number_of_edges()
        density = (2 * n_e) / (n_v * (n_v - 1)) if n_v > 1 else 0.0

        features_dict: Dict[str, SpectralFeatures] = {}
        primary_features: Optional[SpectralFeatures] = None

        for params in param_grid:
            key = f"J={params.J:.3f}_h={params.h:.3f}"
            H = self.builder.build(graph, params)
            sf = self.analyzer.analyse(H)
            features_dict[key] = sf
            if primary_features is None:
                primary_features = sf

        elapsed = (time.perf_counter() - t0) * 1000
        fp = GraphFingerprint(
            graph_id=graph_id, features=features_dict,
            primary_features=primary_features, num_vertices=n_v,
            num_edges=n_e, graph_density=density, timestamp=time.time(),
        )
        logger.info("Fingerprinted '%s': %d vertices, %d edges, %.1f ms",
                     graph_id, n_v, n_e, elapsed)
        return fp

    def fingerprint_weighted(self, graph: Graph, graph_id: str = "unnamed",
                             h_values: Optional[List[float]] = None) -> GraphFingerprint:
        t0 = time.perf_counter()
        h_vals = h_values or [-0.25, -0.5, -1.0, -2.0]
        n_v = graph.number_of_nodes()
        n_e = graph.number_of_edges()
        density = (2 * n_e) / (n_v * (n_v - 1)) if n_v > 1 else 0.0

        features_dict: Dict[str, SpectralFeatures] = {}
        primary_features: Optional[SpectralFeatures] = None

        for h in h_vals:
            key = f"weighted_h={h:.3f}"
            H = self.builder.build_weighted(graph, h=h)
            sf = self.analyzer.analyse(H)
            features_dict[key] = sf
            if primary_features is None:
                primary_features = sf

        elapsed = (time.perf_counter() - t0) * 1000
        return GraphFingerprint(
            graph_id=graph_id, features=features_dict,
            primary_features=primary_features, num_vertices=n_v,
            num_edges=n_e, graph_density=density, timestamp=time.time(),
        )

    def compare(self, fp_a: GraphFingerprint, fp_b: GraphFingerprint) -> float:
        jsd = self.analyzer.jensen_shannon_divergence(
            fp_a.primary_features, fp_b.primary_features)
        vec_a = fp_a.to_feature_vector()
        vec_b = fp_b.to_feature_vector()
        na, nb = np.linalg.norm(vec_a), np.linalg.norm(vec_b)
        if na > 0: vec_a = vec_a / na
        if nb > 0: vec_b = vec_b / nb
        euclidean = float(np.linalg.norm(vec_a - vec_b))
        return 0.5 * jsd + 0.5 * euclidean

    def batch_fingerprint(self, graphs: Dict[str, Graph]) -> Dict[str, GraphFingerprint]:
        return {gid: self.fingerprint(g, graph_id=gid) for gid, g in graphs.items()}
