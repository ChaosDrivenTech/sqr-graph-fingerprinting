"""Minimal DSP routines — replaces scipy.signal dependency.

Implements the signal processing primitives needed for EEG connectivity
estimation using only numpy:
- Welch's method (power spectral density)
- Butterworth bandpass filter (via bilinear transform)
- Hilbert transform (via FFT)
- Coherence estimation
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


# ══════════════════════════════════════════════════════════════════
# Power Spectral Density — Welch's Method
# ══════════════════════════════════════════════════════════════════

def welch(
    x: np.ndarray,
    fs: float = 1.0,
    nperseg: int = 256,
    noverlap: int = -1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate PSD using Welch's method with Hanning window.

    Parameters
    ----------
    x : np.ndarray
        1-D time series.
    fs : float
        Sampling frequency.
    nperseg : int
        Samples per segment.
    noverlap : int
        Overlap samples. Default: nperseg // 2.

    Returns
    -------
    freqs : np.ndarray
        Frequency vector (Hz).
    psd : np.ndarray
        Power spectral density (units²/Hz).
    """
    n = len(x)
    nperseg = min(nperseg, n)
    if noverlap < 0:
        noverlap = nperseg // 2
    step = nperseg - noverlap
    window = np.hanning(nperseg)
    win_norm = np.sum(window ** 2)

    # Segment and compute periodograms
    n_segments = max(1, (n - nperseg) // step + 1)
    n_fft = nperseg
    psd_accum = np.zeros(n_fft // 2 + 1)

    for i in range(n_segments):
        start = i * step
        segment = x[start:start + nperseg] * window
        fft_result = np.fft.rfft(segment, n=n_fft)
        psd_accum += np.abs(fft_result) ** 2

    # Average and normalise
    psd = psd_accum / (n_segments * fs * win_norm)
    # Double-sided to one-sided (except DC and Nyquist)
    psd[1:-1] *= 2

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    return freqs, psd


def cross_spectral_density(
    x: np.ndarray,
    y: np.ndarray,
    fs: float = 1.0,
    nperseg: int = 256,
    noverlap: int = -1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cross-spectral density using Welch's method.

    Parameters
    ----------
    x, y : np.ndarray
        Two 1-D time series of equal length.
    fs, nperseg, noverlap : as in welch().

    Returns
    -------
    freqs : np.ndarray
    csd : np.ndarray (complex)
    """
    n = len(x)
    nperseg = min(nperseg, n)
    if noverlap < 0:
        noverlap = nperseg // 2
    step = nperseg - noverlap
    window = np.hanning(nperseg)
    win_norm = np.sum(window ** 2)

    n_segments = max(1, (n - nperseg) // step + 1)
    n_fft = nperseg
    csd_accum = np.zeros(n_fft // 2 + 1, dtype=np.complex128)

    for i in range(n_segments):
        start = i * step
        seg_x = x[start:start + nperseg] * window
        seg_y = y[start:start + nperseg] * window
        fft_x = np.fft.rfft(seg_x, n=n_fft)
        fft_y = np.fft.rfft(seg_y, n=n_fft)
        csd_accum += fft_x * np.conj(fft_y)

    csd = csd_accum / (n_segments * fs * win_norm)
    csd[1:-1] *= 2

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    return freqs, csd


def coherence(
    x: np.ndarray,
    y: np.ndarray,
    fs: float = 1.0,
    nperseg: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Magnitude-squared coherence C_xy(f).

    C_xy(f) = |P_xy(f)|² / (P_xx(f) · P_yy(f))

    Parameters
    ----------
    x, y : np.ndarray
        Two 1-D signals.
    fs : float
        Sampling rate.
    nperseg : int
        Segment length.

    Returns
    -------
    freqs : np.ndarray
    coh : np.ndarray
        Coherence ∈ [0, 1].
    """
    freqs, pxx = welch(x, fs, nperseg)
    _, pyy = welch(y, fs, nperseg)
    _, pxy = cross_spectral_density(x, y, fs, nperseg)

    denom = pxx * pyy
    denom[denom < 1e-30] = 1e-30
    coh = np.abs(pxy) ** 2 / denom
    coh = np.clip(coh, 0.0, 1.0)
    return freqs, coh


# ══════════════════════════════════════════════════════════════════
# Hilbert Transform
# ══════════════════════════════════════════════════════════════════

def hilbert(x: np.ndarray) -> np.ndarray:
    """Analytic signal via Hilbert transform (FFT method).

    Parameters
    ----------
    x : np.ndarray
        Real-valued 1-D signal.

    Returns
    -------
    np.ndarray
        Complex analytic signal.
    """
    n = len(x)
    X = np.fft.fft(x)
    h = np.zeros(n)
    if n > 0:
        h[0] = 1
        if n % 2 == 0:
            h[n // 2] = 1
            h[1:n // 2] = 2
        else:
            h[1:(n + 1) // 2] = 2
    return np.fft.ifft(X * h)


# ══════════════════════════════════════════════════════════════════
# Butterworth Bandpass Filter
# ══════════════════════════════════════════════════════════════════

def _butter_lowpass_coeffs(order: int, wc: float) -> Tuple[np.ndarray, np.ndarray]:
    """Design a digital Butterworth lowpass filter (b, a) via bilinear transform.

    Parameters
    ----------
    order : int
        Filter order.
    wc : float
        Normalised cutoff frequency (0 < wc < 1, Nyquist = 1).

    Returns
    -------
    b, a : np.ndarray
        Numerator and denominator polynomial coefficients.
    """
    # Pre-warp
    wc_analog = 2.0 * math.tan(math.pi * wc / 2.0)

    # Analog Butterworth poles (left half-plane)
    poles = []
    for k in range(order):
        theta = math.pi * (2 * k + order + 1) / (2 * order)
        s = wc_analog * complex(math.cos(theta), math.sin(theta))
        poles.append(s)

    # Bilinear transform: z = (1 + s/2) / (1 - s/2)
    z_zeros = np.full(order, -1.0 + 0j)  # All zeros at z = -1
    z_poles = np.array([(2.0 + p) / (2.0 - p) for p in poles])

    # Gain normalisation: H(z=1) = 1
    b = np.real(np.poly(z_zeros))
    a = np.real(np.poly(z_poles))
    # Evaluate at z=1
    gain = np.sum(b) / np.sum(a)
    b = b / gain

    return b.astype(np.float64), a.astype(np.float64)


def butter_bandpass(
    order: int,
    low: float,
    high: float,
    fs: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Design Butterworth bandpass filter coefficients.

    Uses cascade of lowpass and highpass (implemented as lowpass
    on transformed signal).

    Parameters
    ----------
    order : int
        Filter order (per pass, so effective order is 2*order).
    low, high : float
        Band edges in Hz.
    fs : float
        Sampling rate in Hz.

    Returns
    -------
    b, a : np.ndarray
        Filter coefficients.
    """
    nyq = fs / 2.0
    wl = low / nyq
    wh = high / nyq

    # Design as cascade: highpass(low) * lowpass(high)
    b_low, a_low = _butter_lowpass_coeffs(order, wh)
    b_high, a_high = _butter_lowpass_coeffs(order, wl)

    # Highpass = allpass - lowpass → spectral inversion
    # For simplicity, use lowpass + spectral inversion
    b_hp = np.copy(b_high)
    b_hp = -b_hp
    b_hp[0] += 1.0  # Add delta function

    # Cascade: convolve coefficients
    b = np.convolve(b_low, b_hp)
    a = np.convolve(a_low, a_high)

    return b, a


def filtfilt(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Zero-phase filtering (forward + backward).

    Parameters
    ----------
    b, a : np.ndarray
        Filter coefficients.
    x : np.ndarray
        1-D signal.

    Returns
    -------
    np.ndarray
        Filtered signal (same length).
    """
    # Forward pass
    y = _lfilter(b, a, x)
    # Backward pass (reverse, filter, reverse)
    y = _lfilter(b, a, y[::-1])[::-1]
    return y


def _lfilter(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Direct-form II transposed IIR filter.

    Parameters
    ----------
    b, a : np.ndarray
        Filter coefficients.
    x : np.ndarray
        Input signal.

    Returns
    -------
    np.ndarray
        Filtered output.
    """
    n = len(x)
    nb = len(b)
    na = len(a)
    order = max(nb, na)

    # Normalise by a[0]
    if a[0] != 1.0:
        b = b / a[0]
        a = a / a[0]

    # Pad coefficients to same length
    b_pad = np.zeros(order)
    a_pad = np.zeros(order)
    b_pad[:nb] = b
    a_pad[:na] = a

    y = np.zeros(n)
    d = np.zeros(order)  # Delay line

    for i in range(n):
        y[i] = b_pad[0] * x[i] + d[0]
        for j in range(order - 1):
            d[j] = b_pad[j + 1] * x[i] - a_pad[j + 1] * y[i] + d[j + 1]
        d[order - 1] = 0.0

    return y


def sosfiltfilt_simple(
    data: np.ndarray,
    low: float,
    high: float,
    fs: float,
    order: int = 4,
) -> np.ndarray:
    """Convenient bandpass + zero-phase filter.

    Parameters
    ----------
    data : np.ndarray
        1-D or 2-D (channels, samples) signal.
    low, high : float
        Band edges in Hz.
    fs : float
        Sampling rate.
    order : int
        Filter order.

    Returns
    -------
    np.ndarray
        Filtered signal.
    """
    b, a = butter_bandpass(order, low, high, fs)

    if data.ndim == 1:
        return filtfilt(b, a, data)
    else:
        result = np.zeros_like(data)
        for ch in range(data.shape[0]):
            result[ch] = filtfilt(b, a, data[ch])
        return result
