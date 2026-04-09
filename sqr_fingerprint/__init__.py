"""SQR Graph Fingerprinting via Quantum Hamiltonians.

Chaos Driven Technologies © 2025-2026. All rights reserved.
Zero external dependencies beyond numpy.
"""

from sqr_fingerprint.core.types import (
    GraphFingerprint, SpectralFeatures, HamiltonianParams,
    BrainState, ClassificationResult, FingerprintConfig,
)
from sqr_fingerprint.core.hamiltonian import HamiltonianBuilder
from sqr_fingerprint.core.spectrum import SpectralAnalyzer
from sqr_fingerprint.core.fingerprint import FingerprintEngine
from sqr_fingerprint.eeg.connectivity import ConnectivityGraphBuilder
from sqr_fingerprint.eeg.adapter import EEGAdapter
from sqr_fingerprint.classifiers.spectral_classifier import SpectralBrainStateClassifier
from sqr_fingerprint.utils.graph import Graph, path_graph, cycle_graph, complete_graph

__version__ = "1.0.0"
