"""EEG → SQR Fingerprint adapter. Numpy only."""

from __future__ import annotations
import logging
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from sqr_fingerprint.core.types import (
    BrainState, ClassificationResult, FingerprintConfig,
    GraphFingerprint, HamiltonianParams,
)
from sqr_fingerprint.core.fingerprint import FingerprintEngine
from sqr_fingerprint.eeg.connectivity import ConnectivityGraphBuilder

logger = logging.getLogger(__name__)


class EEGAdapter:
    def __init__(self, config: Optional[FingerprintConfig] = None) -> None:
        self.config = config or FingerprintConfig()
        self.connectivity = ConnectivityGraphBuilder(self.config)
        self.engine = FingerprintEngine(self.config)

    def process_epoch(self, epoch: np.ndarray, epoch_id: str = "epoch",
                      band: Optional[str] = None) -> GraphFingerprint:
        G = self.connectivity.build_graph(epoch, band=band)
        return self.engine.fingerprint_weighted(G, graph_id=epoch_id)

    def extract_feature_vector(self, epoch: np.ndarray,
                               bands: Optional[List[str]] = None) -> np.ndarray:
        bands = bands or ["alpha", "beta", "theta"]
        vectors = []
        for band in bands:
            fp = self.process_epoch(epoch, band=band)
            vectors.append(fp.to_feature_vector())
        return np.concatenate(vectors)


class SyntheticEEGGenerator:
    def __init__(self, config: Optional[FingerprintConfig] = None, seed: int = 42):
        self.config = config or FingerprintConfig()
        self.rng = np.random.RandomState(seed)
        self.fs = self.config.sample_rate
        self.n_ch = len(self.config.channel_names)

    def generate_epoch(self, state: BrainState, duration: Optional[float] = None,
                       snr_db: float = 10.0) -> np.ndarray:
        dur = duration or self.config.epoch_length
        n_samples = int(self.fs * dur)
        t = np.linspace(0, dur, n_samples, endpoint=False)
        data = np.zeros((self.n_ch, n_samples))
        profiles = self._state_profile(state)

        for ch in range(self.n_ch):
            for band, (amp, freq_center) in profiles.items():
                freq = freq_center + self.rng.uniform(-0.5, 0.5)
                phase = self.rng.uniform(0, 2 * np.pi)
                ch_amp = amp * (1.0 + 0.2 * self.rng.randn())
                data[ch] += ch_amp * np.sin(2 * np.pi * freq * t + phase)

        data = self._add_connectivity_structure(data, state, t)
        noise_power = np.var(data) / (10 ** (snr_db / 10))
        data += self.rng.randn(*data.shape) * np.sqrt(max(noise_power, 1e-10))
        data *= 20.0
        return data

    def generate_dataset(self, n_per_state: int = 50,
                         duration: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        epochs, labels = [], []
        for state in BrainState:
            for _ in range(n_per_state):
                epochs.append(self.generate_epoch(state, duration=duration))
                labels.append(state.value)
        epochs = np.array(epochs)
        labels = np.array(labels)
        idx = self.rng.permutation(len(labels))
        return epochs[idx], labels[idx]

    def _state_profile(self, state: BrainState) -> Dict[str, Tuple[float, float]]:
        if state == BrainState.FOCUSED:
            return {"delta": (0.3, 2.0), "theta": (0.4, 6.0), "alpha": (0.5, 10.0),
                    "beta": (1.2, 20.0), "gamma": (0.8, 38.0)}
        elif state == BrainState.RELAXED:
            return {"delta": (0.3, 2.0), "theta": (0.5, 6.0), "alpha": (1.5, 10.5),
                    "beta": (0.4, 18.0), "gamma": (0.2, 35.0)}
        elif state == BrainState.COGNITIVE_LOAD:
            return {"delta": (0.4, 2.5), "theta": (1.2, 5.5), "alpha": (0.4, 10.0),
                    "beta": (1.0, 22.0), "gamma": (0.6, 40.0)}
        else:
            return {"delta": (1.3, 1.5), "theta": (1.0, 5.0), "alpha": (0.3, 9.0),
                    "beta": (0.2, 16.0), "gamma": (0.1, 33.0)}

    def _add_connectivity_structure(self, data: np.ndarray, state: BrainState,
                                    t: np.ndarray) -> np.ndarray:
        coupling = self._coupling_matrix(state)
        result = data.copy()
        for i in range(data.shape[0]):
            for j in range(data.shape[0]):
                if i != j and coupling[i, j] > 0:
                    result[i] += coupling[i, j] * data[j]
        return result

    def _coupling_matrix(self, state: BrainState) -> np.ndarray:
        C = np.zeros((8, 8))
        if state == BrainState.FOCUSED:
            C[0,4]=C[4,0]=0.6; C[1,5]=C[5,1]=0.6
            C[0,2]=C[2,0]=0.5; C[1,3]=C[3,1]=0.5
            C[2,3]=C[3,2]=0.4; C[0,1]=C[1,0]=0.4
        elif state == BrainState.RELAXED:
            C[6,7]=C[7,6]=0.7; C[4,5]=C[5,4]=0.6
            C[6,4]=C[4,6]=0.5; C[7,5]=C[5,7]=0.5
            C[0,1]=C[1,0]=0.2
        elif state == BrainState.COGNITIVE_LOAD:
            C[0,2]=C[2,0]=0.6; C[1,3]=C[3,1]=0.6
            C[0,1]=C[1,0]=0.5; C[2,3]=C[3,2]=0.5
            C[4,5]=C[5,4]=0.3
        else:
            C[0,1]=C[1,0]=0.3; C[2,3]=C[3,2]=0.3
            C[4,5]=C[5,4]=0.3; C[6,7]=C[7,6]=0.3
            C[0,6]=C[6,0]=0.15; C[1,7]=C[7,1]=0.15
        return C
