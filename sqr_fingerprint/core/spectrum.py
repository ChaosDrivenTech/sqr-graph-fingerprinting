"""Spectral analysis of graph-derived quantum Hamiltonians. Numpy only."""

from __future__ import annotations
import logging
import numpy as np
from sqr_fingerprint.core.types import SpectralFeatures, DEFAULT_BETA

logger = logging.getLogger(__name__)


class SpectralAnalyzer:
    def __init__(self, beta: float = DEFAULT_BETA, num_moments: int = 8, dos_bins: int = 50):
        self.beta = beta
        self.num_moments = num_moments
        self.dos_bins = dos_bins

    def analyse(self, H: np.ndarray) -> SpectralFeatures:
        dim = H.shape[0]
        num_qubits = int(np.log2(dim))
        assert 2 ** num_qubits == dim

        eigenvalues, eigenvectors = np.linalg.eigh(H)
        eigenvalues = np.sort(eigenvalues)

        spectral_gap = float(eigenvalues[1] - eigenvalues[0]) if dim > 1 else 0.0
        spectral_width = float(eigenvalues[-1] - eigenvalues[0])
        centroid = float(np.mean(eigenvalues))
        variance = float(np.var(eigenvalues))
        std = np.sqrt(variance) if variance > 0 else 1e-15
        shifted = eigenvalues - centroid
        skewness = float(np.mean((shifted / std) ** 3)) if std > 1e-15 else 0.0
        kurtosis = float(np.mean((shifted / std) ** 4)) if std > 1e-15 else 0.0

        von_neumann_entropy = self._von_neumann_entropy(eigenvalues)
        ground_state = eigenvectors[:, 0]
        participation_ratio = self._participation_ratio(ground_state)
        spectral_moments = self._spectral_moments(eigenvalues, dim)
        level_spacing_ratio = self._level_spacing_ratio(eigenvalues)
        dos_entropy = self._dos_entropy(eigenvalues)

        return SpectralFeatures(
            eigenvalues=eigenvalues, spectral_gap=spectral_gap,
            spectral_width=spectral_width, spectral_centroid=centroid,
            spectral_variance=variance, spectral_skewness=skewness,
            spectral_kurtosis=kurtosis, von_neumann_entropy=von_neumann_entropy,
            participation_ratio=participation_ratio, spectral_moments=spectral_moments,
            level_spacing_ratio=level_spacing_ratio,
            density_of_states_entropy=dos_entropy, num_qubits=num_qubits,
        )

    def _von_neumann_entropy(self, eigenvalues: np.ndarray) -> float:
        shifted = eigenvalues - eigenvalues[0]
        boltzmann_weights = np.exp(-self.beta * shifted)
        Z = np.sum(boltzmann_weights)
        if Z <= 0:
            return 0.0
        probs = boltzmann_weights / Z
        mask = probs > 1e-300
        return float(-np.sum(probs[mask] * np.log(probs[mask])))

    @staticmethod
    def _participation_ratio(state: np.ndarray) -> float:
        probs = np.abs(state) ** 2
        ipr = np.sum(probs ** 2)
        return float(1.0 / ipr) if ipr > 1e-300 else float(len(state))

    def _spectral_moments(self, eigenvalues: np.ndarray, dim: int) -> np.ndarray:
        moments = np.zeros(self.num_moments, dtype=np.float64)
        for k in range(self.num_moments):
            moments[k] = np.sum(eigenvalues ** (k + 1)) / dim
        return moments

    @staticmethod
    def _level_spacing_ratio(eigenvalues: np.ndarray) -> float:
        spacings = np.diff(eigenvalues)
        spacings = spacings[spacings > 1e-12]
        if len(spacings) < 2:
            return 0.0
        ratios = []
        for i in range(len(spacings) - 1):
            s_n, s_next = spacings[i], spacings[i + 1]
            ratios.append(min(s_n, s_next) / max(s_n, s_next))
        return float(np.mean(ratios))

    def _dos_entropy(self, eigenvalues: np.ndarray) -> float:
        if len(eigenvalues) < 2:
            return 0.0
        counts, _ = np.histogram(eigenvalues, bins=self.dos_bins)
        total = np.sum(counts)
        if total == 0:
            return 0.0
        probs = counts / total
        mask = probs > 0
        return float(-np.sum(probs[mask] * np.log(probs[mask])))

    def jensen_shannon_divergence(self, fa: SpectralFeatures, fb: SpectralFeatures) -> float:
        p = self._thermal_distribution(fa.eigenvalues)
        q = self._thermal_distribution(fb.eigenvalues)
        max_len = max(len(p), len(q))
        p_pad, q_pad = np.zeros(max_len), np.zeros(max_len)
        p_pad[:len(p)] = p
        q_pad[:len(q)] = q
        p_pad /= (np.sum(p_pad) + 1e-300)
        q_pad /= (np.sum(q_pad) + 1e-300)
        m = 0.5 * (p_pad + q_pad)
        kl_pm = np.sum(p_pad[p_pad > 1e-300] * np.log(p_pad[p_pad > 1e-300] / m[p_pad > 1e-300]))
        kl_qm = np.sum(q_pad[q_pad > 1e-300] * np.log(q_pad[q_pad > 1e-300] / m[q_pad > 1e-300]))
        return float(0.5 * kl_pm + 0.5 * kl_qm)

    def _thermal_distribution(self, eigenvalues: np.ndarray) -> np.ndarray:
        shifted = eigenvalues - eigenvalues[0]
        weights = np.exp(-self.beta * shifted)
        Z = np.sum(weights)
        return weights / Z if Z > 0 else np.ones_like(weights) / len(weights)
