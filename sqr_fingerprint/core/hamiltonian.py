"""Hamiltonian construction from graph topology. Zero external deps beyond numpy.

H(J,h) = J Σ_{<u,v>∈E} Z_u Z_v  +  h Σ_{i∈V} X_i
"""

from __future__ import annotations
import logging
import numpy as np
from sqr_fingerprint.core.types import HamiltonianParams
from sqr_fingerprint.utils.graph import Graph
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

I2 = np.eye(2, dtype=np.complex128)
SIGMA_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


class HamiltonianBuilder:
    def __init__(self, max_qubits: int = 14) -> None:
        self.max_qubits = max_qubits

    @staticmethod
    def _kron_pauli(n: int, targets: dict) -> np.ndarray:
        matrices = [targets.get(q, I2) for q in range(n)]
        result = matrices[0]
        for m in matrices[1:]:
            result = np.kron(result, m)
        return result

    def build(self, graph: Graph, params: HamiltonianParams = HamiltonianParams()) -> np.ndarray:
        n = graph.number_of_nodes()
        if n == 0:
            raise ValueError("Cannot build Hamiltonian from empty graph.")
        if n > self.max_qubits:
            raise ValueError(f"Graph has {n} vertices, exceeds max_qubits={self.max_qubits}.")

        nodes = graph.nodes()
        node_to_qubit = {node: idx for idx, node in enumerate(nodes)}
        dim = 2 ** n
        H = np.zeros((dim, dim), dtype=np.complex128)

        for u, v in graph.edges():
            qu, qv = node_to_qubit[u], node_to_qubit[v]
            H += params.J * self._kron_pauli(n, {qu: SIGMA_Z, qv: SIGMA_Z})

        for node in nodes:
            q = node_to_qubit[node]
            H += params.h * self._kron_pauli(n, {q: SIGMA_X})

        hermiticity_error = np.max(np.abs(H - H.conj().T))
        if hermiticity_error > 1e-12:
            logger.warning("Hermiticity error: %.2e", hermiticity_error)

        return H.real if np.allclose(H.imag, 0) else H

    def build_weighted(self, graph: Graph, h: float = -0.5) -> np.ndarray:
        n = graph.number_of_nodes()
        if n == 0:
            raise ValueError("Cannot build Hamiltonian from empty graph.")
        if n > self.max_qubits:
            raise ValueError(f"Graph has {n} vertices, exceeds max_qubits={self.max_qubits}.")

        nodes = graph.nodes()
        node_to_qubit = {node: idx for idx, node in enumerate(nodes)}
        dim = 2 ** n
        H = np.zeros((dim, dim), dtype=np.complex128)

        for u, v, data in graph.edges(data=True):
            w = data.get("weight", 1.0)
            qu, qv = node_to_qubit[u], node_to_qubit[v]
            H += w * self._kron_pauli(n, {qu: SIGMA_Z, qv: SIGMA_Z})

        for node in nodes:
            q = node_to_qubit[node]
            H += h * self._kron_pauli(n, {q: SIGMA_X})

        return H.real if np.allclose(H.imag, 0) else H
