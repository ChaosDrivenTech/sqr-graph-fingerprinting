# SQR Graph Fingerprinting

**Graph Structural Fingerprinting via Transverse-Field Ising Model Evolution**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: 66 passing](https://img.shields.io/badge/Tests-66%20passing-brightgreen.svg)](run_tests.py)

A method for characterizing graph topology through quantum mechanical evolution under a Transverse-Field Ising Model (TFIM) Hamiltonian. The approach produces distinguishable, stable measurement distributions that serve as structural fingerprints for graph classification, with direct application to EEG functional connectivity analysis for brain-state characterization.

---

## How It Works

The SQR fingerprinting pipeline:

1. **Graph Input**: Construct or represent a graph from network data
2. **Hamiltonian Construction**: Build a TFIM Hamiltonian H(J,h) = J Σ Z_u Z_v + h Σ X_i from the graph adjacency structure
3. **Spectral Analysis**: Compute eigenvalue spectra and extract 19 invariant features (spectral gap, entropy, participation ratio, etc.)
4. **Multi-Resolution Features**: Generate feature vectors at multiple coupling strengths (J, h parameters) for robustness
5. **Fingerprint Output**: Produce a structural fingerprint—a measurement distribution that uniquely characterizes the graph topology

The fingerprint is invariant to graph isomorphism (relabeling) and stable under sampling noise. Distances between fingerprints quantify structural dissimilarity.

### Key Properties

- **Topology-Dependent**: Spectral properties directly encode graph structure
- **Quantum-Inspired**: Leverages TFIM evolution (a paradigm in quantum annealing and simulation)
- **Zero External Dependencies**: Pure Python + NumPy; no TDA, persistent homology, or complex libraries required
- **Efficient**: Suitable for graphs with up to ~15 vertices (Hilbert space dimension 2^N scales factorially)
- **Interpretable**: Feature vector (19 elements) captures well-understood spectral invariants

---

## Installation

### Requirements

- Python 3.9 or later
- NumPy ≥ 1.20

### Setup

```bash
# Clone the repository
git clone https://github.com/chaosdriventech/sqr-graph-fingerprinting.git
cd sqr-graph-fingerprinting

# Install in development mode
pip install -e .

# Or, install with pip directly
pip install -e .
```

---

## Quick Start

### Basic Fingerprinting

```python
from sqr_fingerprint import FingerprintEngine, Graph

# Create a simple cycle graph
G = Graph()
G.add_edges_from([(0,1), (1,2), (2,3), (3,0)])

# Generate fingerprint
engine = FingerprintEngine()
fp = engine.fingerprint(G, graph_id="C4_cycle")

# Inspect features
print(f"Number of vertices: {fp.num_vertices}")
print(f"Number of edges: {fp.num_edges}")
print(f"Spectral gap: {fp.primary_features.spectral_gap:.6f}")
print(f"Von Neumann entropy: {fp.primary_features.von_neumann_entropy:.4f}")
print(f"Graph density: {fp.graph_density:.4f}")

# Extract feature vector for machine learning
feature_vector = fp.to_feature_vector()  # 19 features
```

### Comparing Two Graphs

```python
from sqr_fingerprint.utils.graph import path_graph, cycle_graph

engine = FingerprintEngine()

# Path vs. cycle: both 5 vertices, different topology
fp_path = engine.fingerprint(path_graph(5), "P5")
fp_cycle = engine.fingerprint(cycle_graph(5), "C5")

# Spectral distance: 0 for isomorphic graphs, >0 for topologically different
distance = engine.compare(fp_path, fp_cycle)
print(f"Structural distance P5→C5: {distance:.6f}")
```

### Batch Processing

```python
graphs = {
    "star_6": star_graph(6),
    "complete_4": complete_graph(4),
    "random_gnm": gnm_random_graph(n=6, m=8, seed=42),
}

fingerprints = engine.batch_fingerprint(graphs)
for graph_id, fp in fingerprints.items():
    print(f"{graph_id}: gap={fp.primary_features.spectral_gap:.4f}")
```

---

## EEG Application: Brain-State Classification

The package includes an adapter to apply graph fingerprinting to functional connectivity graphs derived from EEG data.

### Workflow

```python
from sqr_fingerprint.eeg.adapter import EEGAdapter, SyntheticEEGGenerator
from sqr_fingerprint.core.types import FingerprintConfig, HamiltonianParams, BrainState

# Configure fingerprinting for EEG
config = FingerprintConfig(
    connectivity_threshold=0.3,
    param_grid=[HamiltonianParams(J=1.0, h=-0.5)]
)

# Initialize adapter
adapter = EEGAdapter(config)

# Generate synthetic EEG data (8 channels, 512 samples)
generator = SyntheticEEGGenerator(seed=42)
eeg_epoch = generator.generate_epoch(BrainState.FOCUSED)  # shape (8, 512)

# Convert EEG → connectivity graph → fingerprint
fingerprint = adapter.process_epoch(eeg_epoch)

# Extract feature vector for classification
features = adapter.extract_feature_vector(eeg_epoch, bands=["alpha", "beta"])
print(f"Feature vector shape: {features.shape}")
```

### Brain-State Classification

```python
from sqr_fingerprint.classifiers.spectral_classifier import SpectralBrainStateClassifier

# Train classifier
clf = SpectralBrainStateClassifier(config=config, bands=["alpha"], temperature=1.0)
epochs, labels = generator.generate_dataset(n_per_state=10)
metrics = clf.fit(epochs, labels)

print(f"Training metrics: {metrics}")

# Predict on new data
test_epoch = generator.generate_epoch(BrainState.DROWSY)
result = clf.predict(test_epoch)

print(f"Predicted state: {result.predicted_state}")
print(f"Confidence: {result.confidence:.2%}")
print(f"Per-state probabilities: {result.probabilities}")
```

#### Supported Brain States

- `BrainState.FOCUSED` (0)
- `BrainState.RELAXED` (1)
- `BrainState.COGNITIVE_LOAD` (2)
- `BrainState.DROWSY` (3)

#### Connectivity Metrics

- Coherence (spectral)
- Phase Locking Value (PLV)
- Pearson correlation
- Mutual information (supported in metrics)

#### Frequency Bands

- `"delta"` (0.5–4 Hz)
- `"theta"` (4–8 Hz)
- `"alpha"` (8–12 Hz)
- `"beta"` (12–30 Hz)
- `"gamma"` (30–100 Hz)

---

## Testing

The test suite covers 66 tests across all major components:

```bash
python3 run_tests.py
```

**Test Categories** (11 sections):

1. Constants and Types (5 tests)
2. Graph Data Structure (8 tests)
3. Pauli Matrices and Hamiltonians (6 tests)
4. Spectral Analysis (11 tests)
5. Graph Fingerprinting (8 tests)
6. DSP Primitives (3 tests)
7. EEG Connectivity (5 tests)
8. Synthetic EEG & Adapter (5 tests)
9. Classification (2 tests)
10. Statistical Validation (5 tests)
11. SQR Core Hypothesis: Buer vs. Random (1 test)

Expected runtime: ~3–5 minutes. All tests pass on Python 3.9+.

---

## Project Structure

```
sqr-graph-fingerprinting/
├── sqr_fingerprint/
│   ├── __init__.py              # Public API exports
│   ├── core/
│   │   ├── __init__.py
│   │   ├── types.py             # Constants (PHI, HBAR), data structures
│   │   ├── hamiltonian.py       # TFIM Hamiltonian builder
│   │   ├── spectrum.py          # Eigenvalue analysis + 19 features
│   │   └── fingerprint.py       # Multi-resolution fingerprint engine
│   ├── eeg/
│   │   ├── __init__.py
│   │   ├── connectivity.py      # EEG → graph (coherence, PLV, correlation)
│   │   └── adapter.py           # EEG epoch → fingerprint + synthetic data
│   ├── classifiers/
│   │   ├── __init__.py
│   │   └── spectral_classifier.py  # Nearest-centroid brain-state classifier
│   └── utils/
│       ├── __init__.py
│       ├── graph.py             # Lightweight graph library (adjacency, Laplacian, spectral)
│       ├── dsp.py               # DSP utilities (Welch PSD, coherence, Hilbert, Butterworth)
│       └── statistics.py        # Permutation tests, ER null models, graph invariants
├── run_tests.py                 # 66-test comprehensive suite
├── setup.py                     # Package metadata + install config
├── LICENSE                      # MIT License
├── .gitignore                   # Standard Python .gitignore
├── requirements.txt             # Pinned dependencies
├── CITATION.cff                 # Citation metadata
└── README.md                    # This file
```

---

## API Reference

### Core Classes

#### `Graph`

A lightweight adjacency list implementation.

```python
from sqr_fingerprint.utils.graph import Graph

G = Graph()
G.add_node(0)
G.add_edge(0, 1, weight=0.8)
G.add_edges_from([(1,2), (2,3)])

print(G.number_of_nodes())      # 4
print(G.number_of_edges())      # 3
print(G.is_connected())         # True
print(G.degree(0))             # 1
print(G.laplacian_matrix())    # numpy array (4, 4)
print(G.diameter())            # longest shortest path
```

#### `HamiltonianBuilder`

Constructs TFIM Hamiltonians from graphs.

```python
from sqr_fingerprint.core.hamiltonian import HamiltonianBuilder
from sqr_fingerprint.core.types import HamiltonianParams

builder = HamiltonianBuilder()
H = builder.build(G, HamiltonianParams(J=1.0, h=-0.5))  # 2^N × 2^N matrix
eigenvalues = np.linalg.eigvalsh(H)
```

#### `SpectralAnalyzer`

Extracts spectral features from a Hamiltonian.

```python
from sqr_fingerprint.core.spectrum import SpectralAnalyzer

analyzer = SpectralAnalyzer(beta=1.0, num_moments=8, dos_bins=50)
features = analyzer.analyse(H)  # SpectralFeatures object

print(features.spectral_gap)
print(features.von_neumann_entropy)
print(features.to_feature_vector())  # 19-element array
```

#### `FingerprintEngine`

High-level fingerprinting orchestrator.

```python
from sqr_fingerprint.core.fingerprint import FingerprintEngine

engine = FingerprintEngine()
fp = engine.fingerprint(G, graph_id="my_graph")

# Multi-resolution fingerprints (4 Hamiltonian parameters by default)
print(fp.primary_features)      # SpectralFeatures at J=1.0, h=-0.5
print(fp.multi_resolution_vector())  # 76 features (4 params × 19)

# Compare two fingerprints
distance = engine.compare(fp1, fp2)
```

#### `EEGAdapter`

Bridges EEG data → functional connectivity → fingerprints.

```python
from sqr_fingerprint.eeg.adapter import EEGAdapter

adapter = EEGAdapter(config)
fp = adapter.process_epoch(eeg_data)  # shape (n_channels, n_samples)
features = adapter.extract_feature_vector(eeg_data, bands=["alpha"])
```

#### `SpectralBrainStateClassifier`

Nearest-centroid classifier for brain states.

```python
from sqr_fingerprint.classifiers.spectral_classifier import SpectralBrainStateClassifier

clf = SpectralBrainStateClassifier(config=config, bands=["alpha"], temperature=1.0)
clf.fit(epochs, labels)
result = clf.predict(test_epoch)
```

### Utility Functions

#### Graph Generators

```python
from sqr_fingerprint.utils.graph import (
    path_graph, cycle_graph, complete_graph, star_graph,
    gnm_random_graph
)

P_n = path_graph(n)              # Path with n vertices
C_n = cycle_graph(n)             # Cycle with n vertices
K_n = complete_graph(n)          # Complete graph
S_n = star_graph(n)              # Star with n+1 vertices
G = gnm_random_graph(n, m, seed) # Random graph: n vertices, m edges
```

#### Statistical Functions

```python
from sqr_fingerprint.utils.statistics import (
    permutation_test, generate_er_controls, graph_invariants, spectral_distance_matrix
)

# Null distribution: random graphs with same (n, m)
controls = generate_er_controls(n=10, m=15, k=20, seed=42)

# Permutation test for fingerprint group differences
p_value = permutation_test(fingerprints_a, fingerprints_b, n_permutations=1000)

# Graph topology descriptors
inv = graph_invariants(G)  # dict: density, diameter, clustering, etc.

# Distance matrix between multiple fingerprints
D = spectral_distance_matrix([fp1, fp2, fp3])
```

#### DSP Functions

```python
from sqr_fingerprint.utils.dsp import welch, coherence, hilbert, butter_bandpass

# Welch power spectral density
f, pxx = welch(signal, fs=256, nperseg=256)

# Magnitude-squared coherence
f, cxy = coherence(sig1, sig2, fs=256, nperseg=128)

# Analytic signal (Hilbert transform)
analytic = hilbert(signal)
envelope = np.abs(analytic)

# Butterworth bandpass filter
filtered = butter_bandpass(signal, lowcut, highcut, fs, order=4)
```

---

## Citation

If you use SQR Graph Fingerprinting in your research, please cite:

```bibtex
@software{stevens2026sqr,
  author       = {Stevens, A.A.},
  title        = {SQR Graph Fingerprinting: Graph Structural Fingerprinting
                  via Transverse-Field Ising Model Evolution},
  year         = {2026},
  url          = {https://github.com/chaosdriventech/sqr-graph-fingerprinting},
  organization = {Chaos Driven Technologies}
}
```

Or use the `CITATION.cff` file in this repository.

---

## Research Background

The approach is grounded in quantum annealing and condensed matter physics:

- **Transverse-Field Ising Model (TFIM)**: A fundamental model in quantum statistical mechanics. Time evolution under a TFIM Hamiltonian produces measurement distributions (eigenvector overlaps) that encode the underlying energy landscape.
- **Graph-to-Hamiltonian Mapping**: The graph Laplacian (or adjacency) directly determines the ZZ interaction term in the Hamiltonian. This establishes a fundamental link between topology and quantum dynamics.
- **Spectral Invariants**: Eigenvalue statistics are robust measures of graph structure. Features like spectral gap, entropy, and participation ratio are topological signatures.

See the white paper (available at [chaosdriven.tech](https://chaosdriven.tech)) for detailed mathematical derivations.

---

## License

MIT License. See [LICENSE](LICENSE) file for details.

Copyright (c) 2026 Chaos Driven Technologies.

---

## Contributing

Contributions, issues, and feature requests are welcome. Please open an issue or submit a pull request on GitHub.

---

## Contact

For questions or collaboration inquiries:
- Email: chaos.driven.tech@proton.me
- Web: [chaosdriven.tech](https://chaosdriven.tech)

---

## Acknowledgments

This work was developed at Chaos Driven Technologies with support from quantum computing and neuroscience research communities.

---

**Last Updated**: 2026-04-09  
**Maintainer**: A.A. Stevens  
**Version**: 1.0.0
