"""Core data types for SQR graph fingerprinting.

All mathematical constants, enumerations, and frozen data structures.
Zero external dependencies beyond numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import numpy as np

# ═══════════════════════════════════════════════════════════════════════
# Physical / mathematical constants
# ═══════════════════════════════════════════════════════════════════════

PHI: float = (1.0 + math.sqrt(5.0)) / 2.0
PHI_INV: float = PHI - 1.0
HBAR: float = 1.0
BOLTZMANN: float = 1.0
DEFAULT_BETA: float = 1.0
DEFAULT_DURATION: float = math.pi
DEFAULT_SHOTS: int = 8192
SEED: int = 42


# ═══════════════════════════════════════════════════════════════════════
# Enumerations
# ═══════════════════════════════════════════════════════════════════════

class BrainState(IntEnum):
    FOCUSED = 0
    RELAXED = 1
    COGNITIVE_LOAD = 2
    DROWSY = 3


class ConnectivityMetric(IntEnum):
    COHERENCE = 0
    PHASE_LOCKING_VALUE = 1
    MUTUAL_INFORMATION = 2
    PEARSON_CORRELATION = 3


# ═══════════════════════════════════════════════════════════════════════
# Frozen data structures
# ═══════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class HamiltonianParams:
    """H(J,h) = J Σ Z_u Z_v + h Σ X_i"""
    J: float = 1.0
    h: float = -0.5


@dataclass(frozen=True)
class SpectralFeatures:
    """Spectral features extracted from a graph-derived Hamiltonian."""
    eigenvalues: np.ndarray
    spectral_gap: float
    spectral_width: float
    spectral_centroid: float
    spectral_variance: float
    spectral_skewness: float
    spectral_kurtosis: float
    von_neumann_entropy: float
    participation_ratio: float
    spectral_moments: np.ndarray
    level_spacing_ratio: float
    density_of_states_entropy: float
    num_qubits: int

    def to_feature_vector(self) -> np.ndarray:
        scalars = np.array([
            self.spectral_gap, self.spectral_width,
            self.spectral_centroid, self.spectral_variance,
            self.spectral_skewness, self.spectral_kurtosis,
            self.von_neumann_entropy, self.participation_ratio,
            self.level_spacing_ratio, self.density_of_states_entropy,
            float(self.num_qubits),
        ], dtype=np.float64)
        moments = np.zeros(8, dtype=np.float64)
        n = min(len(self.spectral_moments), 8)
        moments[:n] = self.spectral_moments[:n]
        return np.concatenate([scalars, moments])

    def to_dict(self) -> Dict:
        return {
            "spectral_gap": float(self.spectral_gap),
            "spectral_width": float(self.spectral_width),
            "spectral_centroid": float(self.spectral_centroid),
            "spectral_variance": float(self.spectral_variance),
            "spectral_skewness": float(self.spectral_skewness),
            "spectral_kurtosis": float(self.spectral_kurtosis),
            "von_neumann_entropy": float(self.von_neumann_entropy),
            "participation_ratio": float(self.participation_ratio),
            "level_spacing_ratio": float(self.level_spacing_ratio),
            "density_of_states_entropy": float(self.density_of_states_entropy),
            "num_qubits": self.num_qubits,
            "spectral_moments": self.spectral_moments.tolist(),
        }


@dataclass(frozen=True)
class GraphFingerprint:
    graph_id: str
    features: Dict[str, SpectralFeatures]
    primary_features: SpectralFeatures
    num_vertices: int
    num_edges: int
    graph_density: float
    timestamp: float

    def to_feature_vector(self) -> np.ndarray:
        return self.primary_features.to_feature_vector()

    def multi_resolution_vector(self) -> np.ndarray:
        vectors = []
        for key in sorted(self.features.keys()):
            vectors.append(self.features[key].to_feature_vector())
        return np.concatenate(vectors)


@dataclass(frozen=True)
class ClassificationResult:
    predicted_state: BrainState
    confidence: float
    probabilities: Dict[str, float]
    fingerprint: GraphFingerprint
    feature_vector: np.ndarray
    latency_ms: float


@dataclass
class FingerprintConfig:
    param_grid: List[HamiltonianParams] = field(default_factory=lambda: [
        HamiltonianParams(J=1.0, h=-0.5),
        HamiltonianParams(J=1.0, h=-1.0),
        HamiltonianParams(J=0.5, h=-0.5),
        HamiltonianParams(J=1.5, h=-0.25),
    ])
    beta: float = DEFAULT_BETA
    num_spectral_moments: int = 8
    dos_bins: int = 50
    connectivity_metric: ConnectivityMetric = ConnectivityMetric.COHERENCE
    connectivity_threshold: float = 0.5
    sample_rate: int = 256
    epoch_length: float = 2.0
    channel_names: List[str] = field(
        default_factory=lambda: ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"]
    )
    frequency_bands: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "delta": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 13.0),
            "beta": (13.0, 30.0),
            "gamma": (30.0, 45.0),
        }
    )
