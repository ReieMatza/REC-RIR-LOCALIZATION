"""On-the-fly IR waveform corruption. Labels and FiLM stay on the clean npz."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Tuple

import numpy as np
import torch


def _as_1d_numpy(rir: torch.Tensor) -> np.ndarray:
    x = rir.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _to_like(x: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(
        dtype=like.dtype, device=like.device
    )


def peak_cut_dp(
    rir: torch.Tensor, sr: int, win_s: float = 0.002
) -> torch.Tensor:
    """±win_s window around |rir| peak, matching MyDataset.gen_real_datapair."""
    dp = torch.zeros_like(rir)
    if rir.numel() == 0:
        return dp
    idx = int(torch.argmax(rir.abs()).item())
    half = int(sr * win_s)
    beg = max(0, idx - half)
    end = min(rir.numel(), idx + half)
    dp[beg:end] = rir[beg:end]
    return dp


@dataclass
class CorruptConfig:
    enabled: bool = False
    p: float = 0.8
    sr: int = 16000
    trunc_s: Tuple[float, float] = (0.85, 1.15)
    fade_ms: float = 20.0
    noise_db: Tuple[float, float] = (-58.0, -50.0)
    hp_hz: Tuple[float, float] = (50.0, 100.0)
    tilt_db: Tuple[float, float] = (-4.5, -2.5)
    smear_ms: Tuple[float, float] = (0.5, 1.5)
    scatter_gain: Tuple[float, float] = (0.7, 1.0)
    scatter_ma: Tuple[int, int] = (3, 9)

    @classmethod
    def from_kwargs(cls, kwargs: Mapping[str, Any]) -> "CorruptConfig":
        def _pair(
            key: str, default: Tuple[float, float]
        ) -> Tuple[float, float]:
            val = kwargs.get(key, default)
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                return (float(val[0]), float(val[1]))
            return default

        def _ipair(key: str, default: Tuple[int, int]) -> Tuple[int, int]:
            val = kwargs.get(key, default)
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                return (int(val[0]), int(val[1]))
            return default

        return cls(
            enabled=bool(kwargs.get("rir_corrupt_enabled", False)),
            p=float(kwargs.get("rir_corrupt_p", 0.8)),
            sr=int(kwargs.get("sr", 16000)),
            trunc_s=_pair("rir_corrupt_trunc_s", (0.85, 1.15)),
            fade_ms=float(kwargs.get("rir_corrupt_fade_ms", 20.0)),
            noise_db=_pair("rir_corrupt_noise_db", (-58.0, -50.0)),
            hp_hz=_pair("rir_corrupt_hp_hz", (50.0, 100.0)),
            tilt_db=_pair("rir_corrupt_tilt_db", (-4.5, -2.5)),
            smear_ms=_pair("rir_corrupt_smear_ms", (0.5, 1.5)),
            scatter_gain=_pair("rir_corrupt_scatter_gain", (0.7, 1.0)),
            scatter_ma=_ipair("rir_corrupt_scatter_ma", (3, 9)),
        )


def _maybe(rng: np.random.Generator, p: float, force: bool) -> bool:
    return True if force else bool(rng.random() < p)


def _highpass(x: np.ndarray, sr: int, fc: float) -> np.ndarray:
    if fc <= 0 or x.size < 8:
        return x
    try:
        from scipy.signal import butter, filtfilt

        b, a = butter(2, fc / (0.5 * sr), btype="highpass")
        return filtfilt(b, a, x)
    except Exception:
        alpha = float(np.exp(-2.0 * np.pi * fc / sr))
        y = np.zeros_like(x)
        prev_x = 0.0
        prev_y = 0.0
        for i, xi in enumerate(x):
            yi = xi - prev_x + alpha * prev_y
            y[i] = yi
            prev_x, prev_y = xi, yi
        return y


def _spectral_tilt(
    x: np.ndarray, sr: int, tilt_db: float
) -> np.ndarray:
    """tilt_db is the 4–6 kHz vs 0.5–1 kHz gain in dB (negative = darker)."""
    n = x.size
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    f_ref = 750.0
    f = np.maximum(freqs, 1.0)

    octaves = np.log2(f / f_ref)
    gain = 10.0 ** (tilt_db * octaves / 2.74 / 20.0)
    gain[0] = gain[1] if gain.size > 1 else 1.0
    y = np.fft.irfft(spec * gain, n=n)
    return y


def _pink(rng: np.random.Generator, n: int) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1] if freqs.size > 1 else 1.0
    spec = spec / np.sqrt(freqs)
    y = np.fft.irfft(spec, n=n)
    rms = np.sqrt(np.mean(y * y) + 1e-12)
    return y / rms


def _moving_average(x: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k) | 1)
    kernel = np.ones(k, dtype=np.float64) / k
    return np.convolve(x, kernel, mode="same")


def corrupt_rir(
    rir: torch.Tensor,
    rng: np.random.Generator,
    cfg: CorruptConfig,
    *,
    force_all: bool = False,
) -> torch.Tensor:
    """Corrupt a 1-D IR. Peak-normalize at the end. Empty / all-zero is a no-op."""
    if rir.numel() == 0:
        return rir
    x = _as_1d_numpy(rir)
    peak = np.max(np.abs(x))
    if peak < 1e-12:
        return rir
    x = x / peak
    sr = int(cfg.sr)
    p = float(cfg.p)

    def _renorm(y: np.ndarray) -> np.ndarray:
        pk = np.max(np.abs(y))
        return y / pk if pk > 1e-12 else y

    if _maybe(rng, p, force_all):
        t_max = float(rng.uniform(*cfg.trunc_s))
        n_keep = min(x.size, max(8, int(round(t_max * sr))))
        fade = min(
            n_keep // 4, max(1, int(round(cfg.fade_ms * 0.001 * sr)))
        )
        x = x[:n_keep].copy()
        if fade > 1:
            x[-fade:] *= np.linspace(1.0, 0.0, fade)
        x = _renorm(x)

    if _maybe(rng, p, force_all):
        fc = float(rng.uniform(*cfg.hp_hz))
        x = _renorm(_highpass(x, sr, fc))

    if _maybe(rng, p, force_all):
        tilt = float(rng.uniform(*cfg.tilt_db))
        x = _renorm(_spectral_tilt(x, sr, tilt))

    if _maybe(rng, p, force_all):
        a = float(
            np.clip(
                rng.uniform(*cfg.smear_ms) * sr * 0.001 * 0.12,
                0.04,
                0.16,
            )
        )
        kernel = np.array([0.35 * a, 1.0, a], dtype=np.float64)
        kernel = kernel / kernel.sum()
        x = np.convolve(x, kernel, mode="full")[: x.size]
        peak_i = int(np.argmax(np.abs(x)))
        n_pre = int(sr * 0.003)
        if peak_i > n_pre:
            pre_n = min(n_pre, x.size - peak_i)
            pre = (
                x[peak_i : peak_i + pre_n][::-1]
                * float(rng.uniform(0.12, 0.28))
            )
            x[peak_i - pre_n : peak_i] += pre
        x = _renorm(x)

    if _maybe(rng, p, force_all):
        peak_i = int(np.argmax(np.abs(x)))
        dp_end = min(x.size, peak_i + int(sr * 0.002))
        tail = x[dp_end:].copy()
        if tail.size > 8:
            n_knots = max(2, tail.size // 32)
            knots = rng.uniform(
                cfg.scatter_gain[0], cfg.scatter_gain[1], size=n_knots
            )
            env = np.interp(
                np.arange(tail.size),
                np.linspace(0, tail.size - 1, n_knots),
                knots,
            )
            tail = tail * env
            x = _renorm(np.concatenate([x[:dp_end], tail]))

    if _maybe(rng, p, force_all):
        db = float(rng.uniform(*cfg.noise_db))
        amp = 10.0 ** (db / 20.0)
        x = x + amp * _pink(rng, x.size)

    return _to_like(_renorm(x), rir)
