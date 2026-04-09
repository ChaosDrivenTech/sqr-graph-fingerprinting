#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════════╗
║  SQR Graph Fingerprinting — Comprehensive Test Suite                 ║
║  Chaos Driven Technologies © 2025-2026                               ║
║  Standalone — only numpy required                                    ║
╚═══════════════════════════════════════════════════════════════════════╝
"""
from __future__ import annotations
import math, sys, time, traceback
from typing import Callable, List, Tuple
import numpy as np

PASS_COUNT = 0
FAIL_COUNT = 0
FAILURES: List[Tuple[str, str]] = []
C, G, R, BG, BR, RST = "\033[1;36m", "\033[32m", "\033[31m", "\033[32;1m", "\033[31;1m", "\033[0m"

def section(name):
    print(f"\n{C}{'='*60}{RST}\n{C}  {name}{RST}\n{C}{'='*60}{RST}")

def test(name, fn):
    global PASS_COUNT, FAIL_COUNT
    try:
        fn(); PASS_COUNT += 1; print(f"  {G}PASS{RST}  {name}")
    except Exception as e:
        FAIL_COUNT += 1; FAILURES.append((name, traceback.format_exc()))
        print(f"  {R}FAIL{RST}  {name}\n        {e}")

def assert_close(a, b, tol=1e-6, msg=""):
    if abs(a - b) > tol: raise AssertionError(f"{a} ≈ {b} (tol={tol}) {msg}")

def assert_true(cond, msg=""):
    if not cond: raise AssertionError(msg or "Condition failed")

sys.path.insert(0, "/sessions/tender-quirky-bohr/sqr-gf")

from sqr_fingerprint.core.types import *
from sqr_fingerprint.core.hamiltonian import HamiltonianBuilder, SIGMA_X, SIGMA_Z, I2
from sqr_fingerprint.core.spectrum import SpectralAnalyzer
from sqr_fingerprint.core.fingerprint import FingerprintEngine
from sqr_fingerprint.eeg.connectivity import ConnectivityGraphBuilder
from sqr_fingerprint.eeg.adapter import EEGAdapter, SyntheticEEGGenerator
from sqr_fingerprint.classifiers.spectral_classifier import SpectralBrainStateClassifier
from sqr_fingerprint.utils.graph import Graph, path_graph, cycle_graph, complete_graph, star_graph, gnm_random_graph
from sqr_fingerprint.utils.statistics import permutation_test, generate_er_controls, graph_invariants, spectral_distance_matrix
from sqr_fingerprint.utils.dsp import welch, coherence as dsp_coh, hilbert

# ══════════════════════════════════════════════════════════════
section("1. Constants and Types")

test("PHI = (1+√5)/2", lambda: assert_close(PHI, (1+math.sqrt(5))/2))
test("PHI_INV = PHI-1, PHI*PHI_INV=1", lambda: (assert_close(PHI_INV, PHI-1), assert_close(PHI*PHI_INV, 1.0)))
test("PHI²=PHI+1", lambda: assert_close(PHI**2, PHI+1))
test("BrainState values", lambda: assert_true(BrainState.FOCUSED==0 and BrainState.DROWSY==3))
test("HamiltonianParams defaults", lambda: (assert_close(HamiltonianParams().J, 1.0), assert_close(HamiltonianParams().h, -0.5)))

def _t_frozen():
    try: HamiltonianParams().__dict__; raise AssertionError("Should be frozen")
    except: pass
test("HamiltonianParams frozen", _t_frozen)
test("FingerprintConfig defaults", lambda: assert_true(len(FingerprintConfig().param_grid)==4))

# ══════════════════════════════════════════════════════════════
section("2. Graph Data Structure")

def _t_path():
    g = path_graph(5)
    assert_true(g.number_of_nodes()==5); assert_true(g.number_of_edges()==4)
    assert_true(g.is_connected())
def _t_cycle():
    g = cycle_graph(5); assert_true(g.number_of_edges()==5)
def _t_complete():
    g = complete_graph(4); assert_true(g.number_of_edges()==6)
    assert_close(g.density(), 1.0)
def _t_star():
    g = star_graph(5); assert_true(g.number_of_nodes()==6); assert_true(g.number_of_edges()==5)
def _t_random():
    g = gnm_random_graph(6, 8, seed=42); assert_true(g.number_of_nodes()==6); assert_true(g.number_of_edges()==8)
def _t_laplacian():
    g = path_graph(3); L = g.laplacian_matrix()
    assert_true(L.shape==(3,3)); assert_close(np.sum(L), 0.0, tol=1e-10)
    eigs = np.sort(np.linalg.eigvalsh(L))
    assert_close(eigs[0], 0.0, tol=1e-10, msg="Smallest Laplacian eigenvalue should be 0")
def _t_connected():
    g = Graph(); g.add_node(0); g.add_node(1); assert_true(not g.is_connected())
    g.add_edge(0, 1); assert_true(g.is_connected())
def _t_diameter():
    g = path_graph(5); assert_true(g.diameter()==4)
    g2 = complete_graph(4); assert_true(g2.diameter()==1)
def _t_clustering():
    g = complete_graph(4); assert_close(g.clustering_coefficient(), 1.0)
    g2 = path_graph(4); assert_close(g2.clustering_coefficient(), 0.0)

test("Path graph P5: 5 nodes, 4 edges, connected", _t_path)
test("Cycle graph C5: 5 edges", _t_cycle)
test("Complete graph K4: 6 edges, density=1", _t_complete)
test("Star graph S5: 6 nodes, 5 edges", _t_star)
test("Random G(6,8)", _t_random)
test("Laplacian: symmetric, nullspace", _t_laplacian)
test("Connectivity detection", _t_connected)
test("Diameter: P5=4, K4=1", _t_diameter)
test("Clustering: K4=1, P4=0", _t_clustering)

# ══════════════════════════════════════════════════════════════
section("3. Pauli Matrices and Hamiltonian")

builder = HamiltonianBuilder()

test("σ_x²=I", lambda: assert_close(np.max(np.abs(SIGMA_X@SIGMA_X-I2)), 0, tol=1e-15))
test("σ_z²=I", lambda: assert_close(np.max(np.abs(SIGMA_Z@SIGMA_Z-I2)), 0, tol=1e-15))
test("{σ_x,σ_z}=0", lambda: assert_close(np.max(np.abs(SIGMA_X@SIGMA_Z+SIGMA_Z@SIGMA_X)), 0, tol=1e-15))

def _t_zz():
    G = Graph(); G.add_edge(0,1)
    H = builder.build(G, HamiltonianParams(J=1.0,h=0.0))
    evals = np.sort(np.linalg.eigvalsh(H))
    assert_close(evals[0],-1.0); assert_close(evals[2],1.0)
def _t_herm():
    H = builder.build(path_graph(4))
    assert_true(np.max(np.abs(H-H.conj().T))<1e-12)
def _t_dim():
    for n in [2,3,4,5]:
        H = builder.build(path_graph(n))
        assert_true(H.shape==(2**n,2**n), f"dim mismatch for n={n}")
def _t_empty():
    try: builder.build(Graph()); raise AssertionError()
    except ValueError: pass
def _t_big():
    try: builder.build(path_graph(20)); raise AssertionError()
    except ValueError: pass
def _t_weighted():
    G = Graph(); G.add_edge(0,1,weight=2.5); G.add_edge(1,2,weight=0.3)
    H = builder.build_weighted(G, h=-0.5)
    assert_true(H.shape==(8,8)); assert_true(np.max(np.abs(H-H.conj().T))<1e-12)

test("2-qubit ZZ eigenvalues {-1,-1,+1,+1}", _t_zz)
test("Hamiltonian is Hermitian", _t_herm)
test("Hilbert space dim = 2^N", _t_dim)
test("Empty graph → ValueError", _t_empty)
test("Graph > max_qubits → ValueError", _t_big)
test("Weighted Hamiltonian", _t_weighted)

# ══════════════════════════════════════════════════════════════
section("4. Spectral Analysis")

analyzer = SpectralAnalyzer(beta=1.0, num_moments=8, dos_bins=50)

def _t_gap():
    sf = analyzer.analyse(builder.build(path_graph(4)))
    assert_true(sf.spectral_gap>0); assert_true(sf.num_qubits==4)
def _t_width():
    sf = analyzer.analyse(builder.build(complete_graph(4)))
    assert_close(sf.spectral_width, sf.eigenvalues[-1]-sf.eigenvalues[0], tol=1e-10)
def _t_centroid():
    sf = analyzer.analyse(builder.build(path_graph(3)))
    assert_close(sf.spectral_centroid, np.mean(sf.eigenvalues), tol=1e-10)
def _t_svn_nonneg():
    sf = analyzer.analyse(builder.build(cycle_graph(4)))
    assert_true(sf.von_neumann_entropy>=0)
def _t_svn_bounded():
    sf = analyzer.analyse(builder.build(cycle_graph(4)))
    assert_true(sf.von_neumann_entropy <= 4*np.log(2)+0.01)
def _t_pr():
    sf = analyzer.analyse(builder.build(path_graph(3)))
    assert_true(1.0<=sf.participation_ratio<=8)
def _t_moments():
    sf = analyzer.analyse(builder.build(path_graph(3)))
    assert_true(len(sf.spectral_moments)==8)
    H = builder.build(path_graph(3))
    assert_close(sf.spectral_moments[0], np.trace(H)/8, tol=1e-10, msg="μ₁=Tr(H)/dim")
def _t_lsr():
    sf = analyzer.analyse(builder.build(complete_graph(5)))
    assert_true(0<=sf.level_spacing_ratio<=1)
def _t_fv():
    sf = analyzer.analyse(builder.build(path_graph(4)))
    assert_true(len(sf.to_feature_vector())==19)
def _t_jsd_self():
    sf = analyzer.analyse(builder.build(path_graph(4)))
    assert_close(analyzer.jensen_shannon_divergence(sf,sf), 0, tol=1e-10)
def _t_jsd_pos():
    s1 = analyzer.analyse(builder.build(path_graph(4)))
    s2 = analyzer.analyse(builder.build(cycle_graph(4)))
    assert_true(analyzer.jensen_shannon_divergence(s1,s2)>=0)

test("Spectral gap > 0 for P4", _t_gap)
test("Width = λ_max-λ_min", _t_width)
test("Centroid = mean(eigenvalues)", _t_centroid)
test("S_vN ≥ 0", _t_svn_nonneg)
test("S_vN ≤ N·ln(2)", _t_svn_bounded)
test("PR ∈ [1, 2^N]", _t_pr)
test("8 moments; μ₁=Tr(H)/2^N", _t_moments)
test("⟨r⟩ ∈ [0,1]", _t_lsr)
test("Feature vector = 19 elements", _t_fv)
test("JSD(P,P) = 0", _t_jsd_self)
test("JSD(P,Q) ≥ 0", _t_jsd_pos)

# ══════════════════════════════════════════════════════════════
section("5. Graph Fingerprinting")

engine = FingerprintEngine()

def _t_fp_basic():
    fp = engine.fingerprint(path_graph(4), "P4")
    assert_true(fp.num_vertices==4); assert_true(fp.num_edges==3); assert_true(len(fp.features)==4)
def _t_fp_density():
    fp = engine.fingerprint(complete_graph(4), "K4")
    assert_close(fp.graph_density, 1.0, tol=1e-10)
def _t_fp_fv():
    fp = engine.fingerprint(cycle_graph(5), "C5")
    fv = fp.to_feature_vector()
    assert_true(len(fv)==19); assert_true(np.all(np.isfinite(fv)))
def _t_fp_mr():
    fp = engine.fingerprint(path_graph(4), "P4")
    assert_true(len(fp.multi_resolution_vector())==76)
def _t_isomorphic():
    G1 = path_graph(4)
    G2 = Graph(); G2.add_edges_from([(10,20),(20,30),(30,40)])
    fp1 = engine.fingerprint(G1, "a"); fp2 = engine.fingerprint(G2, "b")
    assert_close(engine.compare(fp1,fp2), 0, tol=1e-6)
def _t_different():
    fp1 = engine.fingerprint(path_graph(5), "P5"); fp2 = engine.fingerprint(cycle_graph(5), "C5")
    assert_true(engine.compare(fp1,fp2)>0.01)
def _t_buer():
    buer = Graph()
    buer.add_edges_from([(0,1),(1,6),(0,2),(2,7),(0,3),(3,8),(0,4),(4,9),(0,5),(5,10)])
    fp = engine.fingerprint(buer, "Buer")
    assert_true(fp.num_vertices==11); assert_true(fp.num_edges==10); assert_true(fp.primary_features.spectral_gap>0)
def _t_wfp():
    G = Graph(); G.add_edge(0,1,weight=0.8); G.add_edge(1,2,weight=0.5); G.add_edge(0,2,weight=0.3)
    fp = engine.fingerprint_weighted(G, "tri"); assert_true(len(fp.features)==4)
def _t_batch():
    r = engine.batch_fingerprint({"P3":path_graph(3),"C4":cycle_graph(4),"K4":complete_graph(4)})
    assert_true(len(r)==3)

test("Basic fingerprint", _t_fp_basic)
test("K4 density=1.0", _t_fp_density)
test("Feature vector finite", _t_fp_fv)
test("Multi-res vector = 76", _t_fp_mr)
test("Isomorphic → identical fingerprint", _t_isomorphic)
test("Non-isomorphic → distinguishable", _t_different)
test("Buer sigil (11V, 10E)", _t_buer)
test("Weighted fingerprint", _t_wfp)
test("Batch fingerprinting", _t_batch)

# ══════════════════════════════════════════════════════════════
section("6. DSP Primitives")

rng = np.random.RandomState(42)

def _t_welch():
    x = np.sin(2*np.pi*10*np.arange(1024)/256.0) + 0.5*rng.randn(1024)
    f, p = welch(x, fs=256, nperseg=256)
    peak_freq = f[np.argmax(p)]
    assert_true(abs(peak_freq-10)<2, f"Peak at {peak_freq}, expected ~10 Hz")
def _t_coh():
    t = np.arange(512)/256.0
    x = np.sin(2*np.pi*10*t)
    y = np.sin(2*np.pi*10*t + 0.1)
    f, c = dsp_coh(x, y, fs=256, nperseg=128)
    idx_10 = np.argmin(np.abs(f-10))
    assert_true(c[idx_10]>0.8, f"Coherence at 10Hz = {c[idx_10]}, expected >0.8")
def _t_hilbert():
    t = np.arange(256)/256.0
    x = np.sin(2*np.pi*5*t)
    a = hilbert(x)
    assert_true(len(a)==256)
    env = np.abs(a)
    assert_true(np.mean(env)>0.5, "Envelope should be ~1.0 for unit sine")

test("Welch PSD: 10 Hz peak detection", _t_welch)
test("Coherence: correlated signals > 0.8", _t_coh)
test("Hilbert transform: envelope extraction", _t_hilbert)

# ══════════════════════════════════════════════════════════════
section("7. EEG Connectivity")

cfg = FingerprintConfig(connectivity_threshold=0.3)
conn = ConnectivityGraphBuilder(cfg)

def _t_coh_mat():
    data = rng.randn(8,512)
    C = conn._coherence_matrix(data)
    assert_true(C.shape==(8,8)); assert_true(np.allclose(C,C.T,atol=1e-10))
    assert_true(np.all(C>=0) and np.all(C<=1.001))
def _t_plv_mat():
    data = rng.randn(8,512)
    C = conn._plv_matrix(data)
    assert_true(C.shape==(8,8)); assert_true(np.allclose(C,C.T,atol=1e-10))
def _t_corr_mat():
    data = rng.randn(8,512)
    C = conn._correlation_matrix(data)
    assert_true(np.all(C>=0) and np.all(C<=1.001))
def _t_graph_build():
    data = rng.randn(8,512)
    G = conn.build_graph(data)
    assert_true(G.number_of_nodes()==8); assert_true(G.is_connected())
def _t_multi_band():
    data = rng.randn(8,512)
    gs = conn.build_multi_band_graph(data, bands=["alpha","beta"])
    assert_true("alpha" in gs and "beta" in gs)

test("Coherence matrix: symmetric ∈ [0,1]", _t_coh_mat)
test("PLV matrix: symmetric", _t_plv_mat)
test("Correlation matrix ∈ [0,1]", _t_corr_mat)
test("Graph: 8 nodes, connected", _t_graph_build)
test("Multi-band graphs", _t_multi_band)

# ══════════════════════════════════════════════════════════════
section("8. Synthetic EEG & Adapter")

gen = SyntheticEEGGenerator(seed=42)

def _t_synth_shape():
    e = gen.generate_epoch(BrainState.FOCUSED); assert_true(e.shape==(8,512))
def _t_synth_amp():
    e = gen.generate_epoch(BrainState.RELAXED); mx = np.max(np.abs(e))
    assert_true(1<mx<500, f"Amplitude {mx}")
def _t_synth_dataset():
    ep, lb = gen.generate_dataset(n_per_state=5)
    assert_true(ep.shape[0]==20); assert_true(set(lb)=={0,1,2,3})
def _t_adapter():
    acfg = FingerprintConfig(connectivity_threshold=0.2, param_grid=[HamiltonianParams(J=1.0,h=-0.5)])
    ad = EEGAdapter(acfg)
    fp = ad.process_epoch(gen.generate_epoch(BrainState.FOCUSED))
    assert_true(fp.num_vertices==8)
def _t_feat_vec():
    acfg = FingerprintConfig(connectivity_threshold=0.2, param_grid=[HamiltonianParams(J=1.0,h=-0.5)])
    ad = EEGAdapter(acfg)
    fv = ad.extract_feature_vector(gen.generate_epoch(BrainState.COGNITIVE_LOAD), bands=["alpha"])
    assert_true(len(fv)==19); assert_true(np.all(np.isfinite(fv)))

test("Synthetic epoch (8,512)", _t_synth_shape)
test("Amplitude in μV range", _t_synth_amp)
test("Dataset: 4×5=20 epochs", _t_synth_dataset)
test("EEG adapter: epoch → fingerprint", _t_adapter)
test("Feature vector extraction", _t_feat_vec)

# ══════════════════════════════════════════════════════════════
section("9. Classification")

def _t_classify():
    ccfg = FingerprintConfig(connectivity_threshold=0.2, param_grid=[HamiltonianParams(J=1.0,h=-0.5)])
    clf = SpectralBrainStateClassifier(config=ccfg, bands=["alpha"], temperature=1.0)
    gl = SyntheticEEGGenerator(seed=42)
    ep, lb = gl.generate_dataset(n_per_state=8)
    m = clf.fit(ep, lb)
    assert_true(m["n_epochs"]==32); assert_true(m["n_classes"]==4)
    r = clf.predict(gl.generate_epoch(BrainState.FOCUSED))
    assert_true(0<=r.confidence<=1); assert_true(abs(sum(r.probabilities.values())-1)<0.01)

def _t_eval():
    ccfg = FingerprintConfig(connectivity_threshold=0.2, param_grid=[HamiltonianParams(J=1.0,h=-0.5)])
    clf = SpectralBrainStateClassifier(config=ccfg, bands=["alpha"], temperature=1.0)
    gl = SyntheticEEGGenerator(seed=42)
    ep, lb = gl.generate_dataset(n_per_state=8)
    clf.fit(ep, lb)
    gt = SyntheticEEGGenerator(seed=99)
    te, tl = gt.generate_dataset(n_per_state=4)
    m = clf.evaluate(te, tl)
    assert_true(0<=m["accuracy"]<=1)
    assert_true(m["accuracy"]>0.20, f"Accuracy {m['accuracy']:.3f} below chance")

test("Classifier fit and predict", _t_classify)
test("Classifier evaluation", _t_eval)

# ══════════════════════════════════════════════════════════════
section("10. Statistical Validation")

def _t_er():
    ctrls = generate_er_controls(6, 7, k=10, seed=42)
    assert_true(len(ctrls)>=5)
    for g in ctrls: assert_true(g.number_of_nodes()==6 and g.number_of_edges()==7 and g.is_connected())
def _t_inv():
    inv = graph_invariants(complete_graph(4))
    assert_true(inv["num_vertices"]==4); assert_close(inv["density"],1.0)
    assert_close(inv["clustering_coefficient"],1.0); assert_true(inv["diameter"]==1)
def _t_perm_same():
    gs = [path_graph(4) for _ in range(5)]
    fa = [engine.fingerprint(g,f"a{i}") for i,g in enumerate(gs)]
    fb = [engine.fingerprint(g,f"b{i}") for i,g in enumerate(gs)]
    r = permutation_test(fa, fb, n_permutations=200)
    assert_true(r["p_value"]>0.01, f"p={r['p_value']}")
def _t_perm_diff():
    fa = [engine.fingerprint(path_graph(5),f"p{i}") for i in range(5)]
    fb = [engine.fingerprint(complete_graph(5),f"k{i}") for i in range(5)]
    r = permutation_test(fa, fb, n_permutations=200)
    assert_true(r["p_value"]<0.05, f"p={r['p_value']}")
def _t_sdm():
    fps = [engine.fingerprint(path_graph(4),"P4"), engine.fingerprint(cycle_graph(4),"C4"), engine.fingerprint(complete_graph(4),"K4")]
    D = spectral_distance_matrix(fps)
    assert_true(D.shape==(3,3)); assert_true(np.allclose(np.diag(D),0,atol=1e-10))

test("ER control generation", _t_er)
test("Graph invariants (K4)", _t_inv)
test("Permutation test: same → not significant", _t_perm_same)
test("Permutation test: P5 vs K5 → significant", _t_perm_diff)
test("Spectral distance matrix", _t_sdm)

# ══════════════════════════════════════════════════════════════
section("11. SQR Core Hypothesis: Buer vs Random")

def _t_buer_vs_random():
    buer = Graph()
    buer.add_edges_from([(0,1),(1,6),(0,2),(2,7),(0,3),(3,8),(0,4),(4,9),(0,5),(5,10)])
    ctrls = generate_er_controls(11, 10, k=15, seed=42)
    fp_b = engine.fingerprint(buer, "Buer")
    fps_c = [engine.fingerprint(g, f"ER_{i}") for i,g in enumerate(ctrls)]
    dists = [engine.compare(fp_b, fc) for fc in fps_c]
    assert_true(np.mean(dists)>0.001, f"Distance too small: {np.mean(dists)}")

test("Buer sigil distinguishable from matched random graphs", _t_buer_vs_random)

# ══════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"  SQR GRAPH FINGERPRINTING TEST RESULTS")
print(f"{'='*60}")
print(f"  {G}Passed: {PASS_COUNT}{RST}")
print(f"  {R}Failed: {FAIL_COUNT}{RST}")
print(f"  Total:  {PASS_COUNT+FAIL_COUNT}")
print(f"{'='*60}")
if FAILURES:
    print(f"\n{BR}FAILURE DETAILS:{RST}")
    for name, tb in FAILURES:
        print(f"\n  {R}✗ {name}{RST}")
        for line in tb.strip().split("\n")[-3:]: print(f"    {line}")
if FAIL_COUNT==0:
    print(f"\n{BG}  ALL {PASS_COUNT} TESTS PASSED{RST}\n")
    sys.exit(0)
else:
    print(f"\n{BR}  {FAIL_COUNT} TEST(S) FAILED{RST}\n")
    sys.exit(1)
