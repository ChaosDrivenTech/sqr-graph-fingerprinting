"""EEG functional connectivity graph construction. Numpy only."""

from __future__ import annotations
import logging
from typing import Dict, List, Optional, Tuple
import numpy as np

from sqr_fingerprint.core.types import ConnectivityMetric, FingerprintConfig
from sqr_fingerprint.utils.graph import Graph
from sqr_fingerprint.utils.dsp import welch, coherence as dsp_coherence, hilbert, sosfiltfilt_simple

logger = logging.getLogger(__name__)


class ConnectivityGraphBuilder:
    def __init__(self, config: Optional[FingerprintConfig] = None) -> None:
        self.config = config or FingerprintConfig()
        self.sample_rate = self.config.sample_rate
        self.channel_names = self.config.channel_names
        self.n_channels = len(self.channel_names)
        self.threshold = self.config.connectivity_threshold
        self.metric = self.config.connectivity_metric

    def build_graph(self, epoch: np.ndarray, band: Optional[str] = None,
                    metric_override: Optional[ConnectivityMetric] = None) -> Graph:
        if epoch.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {epoch.shape}")
        n_ch = epoch.shape[0]
        metric = metric_override or self.metric

        if band and band in self.config.frequency_bands:
            low, high = self.config.frequency_bands[band]
            epoch = self._bandpass_filter(epoch, low, high)

        if metric == ConnectivityMetric.COHERENCE:
            C = self._coherence_matrix(epoch)
        elif metric == ConnectivityMetric.PHASE_LOCKING_VALUE:
            C = self._plv_matrix(epoch)
        elif metric == ConnectivityMetric.MUTUAL_INFORMATION:
            C = self._mi_matrix(epoch)
        else:
            C = self._correlation_matrix(epoch)

        return self._matrix_to_graph(C, n_ch)

    def build_multi_band_graph(self, epoch: np.ndarray,
                               bands: Optional[List[str]] = None) -> Dict[str, Graph]:
        bands = bands or list(self.config.frequency_bands.keys())
        return {band: self.build_graph(epoch, band=band) for band in bands}

    def connectivity_matrix(self, epoch: np.ndarray, band: Optional[str] = None) -> np.ndarray:
        if band and band in self.config.frequency_bands:
            low, high = self.config.frequency_bands[band]
            epoch = self._bandpass_filter(epoch, low, high)
        if self.metric == ConnectivityMetric.COHERENCE:
            return self._coherence_matrix(epoch)
        elif self.metric == ConnectivityMetric.PHASE_LOCKING_VALUE:
            return self._plv_matrix(epoch)
        elif self.metric == ConnectivityMetric.MUTUAL_INFORMATION:
            return self._mi_matrix(epoch)
        return self._correlation_matrix(epoch)

    def _coherence_matrix(self, data: np.ndarray) -> np.ndarray:
        n_ch = data.shape[0]
        C = np.eye(n_ch, dtype=np.float64)
        nperseg = min(256, data.shape[1])
        for i in range(n_ch):
            for j in range(i + 1, n_ch):
                _, coh = dsp_coherence(data[i], data[j], fs=self.sample_rate, nperseg=nperseg)
                mean_coh = float(np.mean(coh))
                C[i, j] = C[j, i] = mean_coh
        return C

    def _plv_matrix(self, data: np.ndarray) -> np.ndarray:
        n_ch = data.shape[0]
        C = np.eye(n_ch, dtype=np.float64)
        phases = np.zeros_like(data)
        for ch in range(n_ch):
            analytic = hilbert(data[ch])
            phases[ch] = np.angle(analytic)
        for i in range(n_ch):
            for j in range(i + 1, n_ch):
                phase_diff = phases[i] - phases[j]
                plv = float(np.abs(np.mean(np.exp(1j * phase_diff))))
                C[i, j] = C[j, i] = plv
        return C

    def _mi_matrix(self, data: np.ndarray) -> np.ndarray:
        n_ch = data.shape[0]
        n_bins = max(10, int(np.sqrt(data.shape[1])))
        C = np.eye(n_ch, dtype=np.float64)
        marginal_H = np.zeros(n_ch)
        for i in range(n_ch):
            counts, _ = np.histogram(data[i], bins=n_bins)
            probs = counts / np.sum(counts)
            mask = probs > 0
            marginal_H[i] = -np.sum(probs[mask] * np.log(probs[mask]))
        for i in range(n_ch):
            for j in range(i + 1, n_ch):
                hist_2d, _, _ = np.histogram2d(data[i], data[j], bins=n_bins)
                jp = hist_2d / np.sum(hist_2d)
                mask = jp > 0
                joint_H = -np.sum(jp[mask] * np.log(jp[mask]))
                mi = marginal_H[i] + marginal_H[j] - joint_H
                max_mi = min(marginal_H[i], marginal_H[j])
                nmi = np.clip(mi / max_mi if max_mi > 0 else 0.0, 0.0, 1.0)
                C[i, j] = C[j, i] = nmi
        return C

    def _correlation_matrix(self, data: np.ndarray) -> np.ndarray:
        R = np.corrcoef(data)
        R = np.nan_to_num(R, nan=0.0)
        return np.abs(R)

    def _matrix_to_graph(self, C: np.ndarray, n_ch: int) -> Graph:
        names = self.channel_names[:n_ch] if n_ch <= len(self.channel_names) \
            else [f"Ch{i}" for i in range(n_ch)]
        G = Graph()
        for i in range(n_ch):
            G.add_node(i, label=names[i])
        for i in range(n_ch):
            for j in range(i + 1, n_ch):
                if C[i, j] >= self.threshold:
                    G.add_edge(i, j, weight=float(C[i, j]))

        if not G.is_connected() and G.number_of_nodes() > 1:
            components = G.connected_components()
            for k in range(len(components) - 1):
                best_w, best_i, best_j = -1, 0, 0
                for ni in components[k]:
                    for nj in components[k + 1]:
                        w = C[ni, nj]
                        if w > best_w:
                            best_w, best_i, best_j = w, ni, nj
                G.add_edge(best_i, best_j, weight=max(best_w, 0.01))
        return G

    def _bandpass_filter(self, data: np.ndarray, low: float, high: float) -> np.ndarray:
        nyq = self.sample_rate / 2.0
        if low / nyq >= 0.99 or high / nyq <= 0.01 or low >= high:
            return data
        return sosfiltfilt_simple(data, low, high, self.sample_rate, order=2)
