"""Brain-state classifier using SQR spectral fingerprints. Numpy only."""

from __future__ import annotations
import logging
import time
from typing import Dict, List, Optional
import numpy as np

from sqr_fingerprint.core.types import (
    BrainState, ClassificationResult, FingerprintConfig,
    GraphFingerprint, HamiltonianParams,
)
from sqr_fingerprint.eeg.adapter import EEGAdapter, SyntheticEEGGenerator

logger = logging.getLogger(__name__)


class SpectralBrainStateClassifier:
    def __init__(self, config: Optional[FingerprintConfig] = None,
                 temperature: float = 1.0, bands: Optional[List[str]] = None,
                 regularisation: float = 1e-4):
        self.config = config or FingerprintConfig()
        self.adapter = EEGAdapter(self.config)
        self.temperature = temperature
        self.bands = bands or ["alpha", "beta", "theta"]
        self.regularisation = regularisation
        self.centroids: Dict[int, np.ndarray] = {}
        self.covariances: Dict[int, np.ndarray] = {}
        self.inv_covariances: Dict[int, np.ndarray] = {}
        self.feature_dim: int = 0
        self.is_fitted: bool = False
        self.feature_mean: Optional[np.ndarray] = None
        self.feature_std: Optional[np.ndarray] = None

    def fit(self, epochs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        t0 = time.perf_counter()
        n_epochs = len(labels)
        features = []
        for i in range(n_epochs):
            fv = self.adapter.extract_feature_vector(epochs[i], bands=self.bands)
            features.append(fv)

        X = np.array(features)
        self.feature_dim = X.shape[1]
        self.feature_mean = np.mean(X, axis=0)
        self.feature_std = np.std(X, axis=0)
        self.feature_std[self.feature_std < 1e-10] = 1.0
        X_norm = (X - self.feature_mean) / self.feature_std

        unique_labels = np.unique(labels)
        class_counts = {}
        for c in unique_labels:
            mask = labels == c
            X_c = X_norm[mask]
            n_c = X_c.shape[0]
            class_counts[int(c)] = n_c
            self.centroids[int(c)] = np.mean(X_c, axis=0)
            cov = np.cov(X_c, rowvar=False) if n_c > 1 else np.eye(self.feature_dim)
            if cov.ndim == 0:
                cov = np.eye(self.feature_dim) * float(cov)
            cov += self.regularisation * np.eye(self.feature_dim)
            self.covariances[int(c)] = cov
            try:
                self.inv_covariances[int(c)] = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                self.inv_covariances[int(c)] = np.linalg.pinv(cov)

        self.is_fitted = True
        correct = sum(1 for i in range(n_epochs) if self._predict_norm(X_norm[i]) == labels[i])
        loo_accuracy = correct / n_epochs
        elapsed = time.perf_counter() - t0
        return {"n_epochs": n_epochs, "n_classes": len(unique_labels),
                "feature_dim": self.feature_dim, "loo_accuracy": loo_accuracy,
                "fit_time_s": elapsed, **{f"class_{c}_count": n for c, n in class_counts.items()}}

    def predict(self, epoch: np.ndarray) -> ClassificationResult:
        if not self.is_fitted:
            raise RuntimeError("Classifier not fitted.")
        t0 = time.perf_counter()
        fv = self.adapter.extract_feature_vector(epoch, bands=self.bands)
        fp = self.adapter.process_epoch(epoch, epoch_id="predict")
        fv_norm = (fv - self.feature_mean) / self.feature_std

        distances = {}
        for c, centroid in self.centroids.items():
            diff = fv_norm - centroid
            d = np.sqrt(max(0, diff @ self.inv_covariances[c] @ diff))
            distances[c] = d

        sorted_c = sorted(distances.keys())
        neg_d = np.array([-distances[c] / self.temperature for c in sorted_c])
        neg_d -= np.max(neg_d)
        exp_d = np.exp(neg_d)
        probs = exp_d / np.sum(exp_d)

        prob_dict = {BrainState(c).name: float(probs[i]) for i, c in enumerate(sorted_c)}
        pred_idx = sorted_c[np.argmax(probs)]
        latency = (time.perf_counter() - t0) * 1000
        return ClassificationResult(
            predicted_state=BrainState(pred_idx), confidence=float(np.max(probs)),
            probabilities=prob_dict, fingerprint=fp, feature_vector=fv, latency_ms=latency)

    def _predict_norm(self, fv_norm: np.ndarray) -> int:
        best_c, best_d = 0, float("inf")
        for c, centroid in self.centroids.items():
            diff = fv_norm - centroid
            d = np.sqrt(max(0, diff @ self.inv_covariances[c] @ diff))
            if d < best_d:
                best_d, best_c = d, c
        return best_c

    def evaluate(self, epochs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError("Classifier not fitted.")
        n = len(labels)
        predictions = np.zeros(n, dtype=int)
        confidences = np.zeros(n)
        for i in range(n):
            result = self.predict(epochs[i])
            predictions[i] = result.predicted_state.value
            confidences[i] = result.confidence

        accuracy = float(np.mean(predictions == labels))
        metrics = {"accuracy": accuracy, "mean_confidence": float(np.mean(confidences))}
        for state in BrainState:
            c = state.value
            tp = np.sum((labels == c) & (predictions == c))
            fp = np.sum((labels != c) & (predictions == c))
            fn = np.sum((labels == c) & (predictions != c))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            metrics[f"{state.name}_precision"] = prec
            metrics[f"{state.name}_recall"] = rec
            metrics[f"{state.name}_f1"] = f1
        return metrics
