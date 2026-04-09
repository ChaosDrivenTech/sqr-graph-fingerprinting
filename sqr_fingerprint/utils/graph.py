"""Lightweight graph data structure — replaces networkx dependency.

Provides the minimal graph API needed by the SQR fingerprinting pipeline:
adjacency list storage, weighted edges, node attributes, connectivity
testing, and standard graph generators (path, cycle, complete, random).
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple


class Graph:
    """Undirected weighted graph with node/edge attributes.

    Stored as an adjacency dict of dicts:
        _adj[u][v] = {"weight": w, ...}
    """

    def __init__(self) -> None:
        self._adj: Dict[int, Dict[int, Dict[str, Any]]] = {}
        self._node_attr: Dict[int, Dict[str, Any]] = {}

    # ── Node operations ───────────────────────────────────────────

    def add_node(self, n: int, **attrs) -> None:
        if n not in self._adj:
            self._adj[n] = {}
        self._node_attr.setdefault(n, {}).update(attrs)

    def add_nodes_from(self, nodes) -> None:
        for n in nodes:
            self.add_node(n)

    def nodes(self) -> List[int]:
        return sorted(self._adj.keys())

    def number_of_nodes(self) -> int:
        return len(self._adj)

    def node_attr(self, n: int) -> Dict[str, Any]:
        return self._node_attr.get(n, {})

    def degree(self, n: Optional[int] = None):
        if n is not None:
            return len(self._adj.get(n, {}))
        return [(node, len(nbrs)) for node, nbrs in sorted(self._adj.items())]

    # ── Edge operations ───────────────────────────────────────────

    def add_edge(self, u: int, v: int, **attrs) -> None:
        self.add_node(u)
        self.add_node(v)
        self._adj[u][v] = attrs
        self._adj[v][u] = attrs.copy()

    def add_edges_from(self, edges) -> None:
        for edge in edges:
            if len(edge) == 2:
                self.add_edge(edge[0], edge[1])
            elif len(edge) == 3:
                self.add_edge(edge[0], edge[1], **edge[2])

    def has_edge(self, u: int, v: int) -> bool:
        return u in self._adj and v in self._adj[u]

    def edges(self, data: bool = False) -> List:
        seen: Set[Tuple[int, int]] = set()
        result = []
        for u in sorted(self._adj):
            for v, attrs in sorted(self._adj[u].items()):
                if (v, u) not in seen:
                    seen.add((u, v))
                    if data:
                        result.append((u, v, attrs))
                    else:
                        result.append((u, v))
        return result

    def number_of_edges(self) -> int:
        return len(self.edges())

    def edge_data(self, u: int, v: int) -> Dict[str, Any]:
        return self._adj.get(u, {}).get(v, {})

    def neighbors(self, n: int) -> List[int]:
        return sorted(self._adj.get(n, {}).keys())

    # ── Connectivity ──────────────────────────────────────────────

    def is_connected(self) -> bool:
        if self.number_of_nodes() <= 1:
            return True
        start = next(iter(self._adj))
        visited = set()
        queue = deque([start])
        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            for nbr in self._adj[node]:
                if nbr not in visited:
                    queue.append(nbr)
        return len(visited) == len(self._adj)

    def connected_components(self) -> List[Set[int]]:
        visited: Set[int] = set()
        components = []
        for node in self._adj:
            if node not in visited:
                comp: Set[int] = set()
                queue = deque([node])
                while queue:
                    n = queue.popleft()
                    if n in comp:
                        continue
                    comp.add(n)
                    visited.add(n)
                    for nbr in self._adj[n]:
                        if nbr not in comp:
                            queue.append(nbr)
                components.append(comp)
        return components

    # ── Graph metrics ─────────────────────────────────────────────

    def density(self) -> float:
        n = self.number_of_nodes()
        if n <= 1:
            return 0.0
        m = self.number_of_edges()
        return (2.0 * m) / (n * (n - 1))

    def clustering_coefficient(self) -> float:
        """Average local clustering coefficient."""
        coeffs = []
        for v in self._adj:
            nbrs = list(self._adj[v].keys())
            k = len(nbrs)
            if k < 2:
                coeffs.append(0.0)
                continue
            triangles = 0
            for i in range(k):
                for j in range(i + 1, k):
                    if self.has_edge(nbrs[i], nbrs[j]):
                        triangles += 1
            max_triangles = k * (k - 1) / 2
            coeffs.append(triangles / max_triangles)
        return sum(coeffs) / len(coeffs) if coeffs else 0.0

    def diameter(self) -> int:
        """Diameter (longest shortest path). Graph must be connected."""
        if not self.is_connected():
            return -1
        max_dist = 0
        for start in self._adj:
            dist = self._bfs_distances(start)
            max_dist = max(max_dist, max(dist.values()))
        return max_dist

    def radius(self) -> int:
        if not self.is_connected():
            return -1
        eccentricities = []
        for start in self._adj:
            dist = self._bfs_distances(start)
            eccentricities.append(max(dist.values()))
        return min(eccentricities)

    def _bfs_distances(self, start: int) -> Dict[int, int]:
        dist = {start: 0}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for nbr in self._adj[node]:
                if nbr not in dist:
                    dist[nbr] = dist[node] + 1
                    queue.append(nbr)
        return dist

    # ── Laplacian ─────────────────────────────────────────────────

    def laplacian_matrix(self) -> "numpy.ndarray":
        """Compute the graph Laplacian L = D - A."""
        import numpy as np
        nodes = self.nodes()
        n = len(nodes)
        node_idx = {node: i for i, node in enumerate(nodes)}
        L = np.zeros((n, n), dtype=np.float64)
        for u in nodes:
            i = node_idx[u]
            for v in self._adj[u]:
                j = node_idx[v]
                w = self._adj[u][v].get("weight", 1.0)
                L[i, j] -= w
                L[i, i] += w
        return L

    def copy(self) -> "Graph":
        g = Graph()
        for n, attrs in self._node_attr.items():
            g.add_node(n, **attrs)
        for u, v, data in self.edges(data=True):
            g.add_edge(u, v, **data)
        return g


# ══════════════════════════════════════════════════════════════════
# Standard graph generators
# ══════════════════════════════════════════════════════════════════

def path_graph(n: int) -> Graph:
    """Path graph P_n: 0-1-2-..-(n-1)."""
    g = Graph()
    for i in range(n):
        g.add_node(i)
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g


def cycle_graph(n: int) -> Graph:
    """Cycle graph C_n."""
    g = path_graph(n)
    if n > 2:
        g.add_edge(n - 1, 0)
    return g


def complete_graph(n: int) -> Graph:
    """Complete graph K_n."""
    g = Graph()
    for i in range(n):
        g.add_node(i)
    for i in range(n):
        for j in range(i + 1, n):
            g.add_edge(i, j)
    return g


def star_graph(n: int) -> Graph:
    """Star graph S_n: center 0 connected to 1..n."""
    g = Graph()
    for i in range(n + 1):
        g.add_node(i)
    for i in range(1, n + 1):
        g.add_edge(0, i)
    return g


def gnm_random_graph(n: int, m: int, seed: int = 42) -> Graph:
    """Erdős-Rényi G(n,m) random graph."""
    rng = random.Random(seed)
    g = Graph()
    for i in range(n):
        g.add_node(i)

    all_edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if m > len(all_edges):
        m = len(all_edges)
    chosen = rng.sample(all_edges, m)
    for u, v in chosen:
        g.add_edge(u, v)
    return g
