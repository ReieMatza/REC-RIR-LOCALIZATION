"""RIR statistics of SS1/SS2/W (numpy and scipy only; used from both environments)."""
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

FS = 16000


def arrival(h):
    return np.abs(resample_poly(h, 8, 1)).argmax() / (8 * FS) * 1e3


def early(h, t0, hp=False):
    """Energies relative to the direct sound (dB); t0 = direct time in samples."""
    if hp:
        h = sosfiltfilt(butter(6, 4000, "high", fs=FS, output="sos"), h)
    i = lambda ms: int(round(t0 + ms * FS / 1e3))  # noqa: E731
    e = lambda a, b: float((h[max(0, i(a)):max(0, i(b))] ** 2).sum())  # noqa: E731
    d = e(-.5, .5)
    return 10 * np.log10(e(.5, 5) / d), 10 * np.log10(e(5, 50) / d)


def edc(h):
    c = np.cumsum((h ** 2)[::-1])[::-1]
    return 10 * np.log10(np.maximum(c / c[0], 1e-12))


def t20(h, t0):
    e = edc(h[int(max(0, t0 - 8)):]); a, b = np.argmax(e <= -5), np.argmax(e <= -25)
    p = np.polyfit(np.arange(a, b) / FS, e[a:b], 1)
    return -60 / p[0]
