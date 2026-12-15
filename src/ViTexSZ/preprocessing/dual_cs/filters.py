from __future__ import annotations

import math

import numpy as np


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _cos_ramp(x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    return 0.5 - 0.5 * math.cos(math.pi * x)


def filter_gain(f: float, fs: float, opts: dict) -> float:
    low = max(0.0, float(opts.get("low") or 0))
    high = max(0.0, float(opts.get("high") or 0))
    notch = opts.get("notch")
    base = float(notch) if notch in ("50", "60") else 0.0
    g = 1.0
    if low > 0:
        tw = min(low, max(0.5, low * 0.5))
        g *= _cos_ramp((f - (low - tw)) / (2 * tw))
    if high > 0:
        tw = max(1.0, high * 0.15)
        g *= 1.0 - _cos_ramp((f - (high - tw)) / (2 * tw))
    if base > 0:
        nyq = fs / 2.0
        fwhm = 2.0
        sigma = fwhm / 2.355
        h = 1
        while h * base <= nyq + fwhm:
            d = f - h * base
            g *= 1.0 - math.exp(-(d * d) / (2.0 * sigma * sigma))
            h += 1
    return g


def _fft(re: np.ndarray, im: np.ndarray) -> None:
    n = re.shape[0]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re[i], re[j] = (re[j], re[i])
            im[i], im[j] = (im[j], im[i])
    length = 2
    while length <= n:
        ang = -2.0 * math.pi / length
        wlen_r = math.cos(ang)
        wlen_i = math.sin(ang)
        for i in range(0, n, length):
            wr = 1.0
            wi = 0.0
            half = length // 2
            for j in range(half):
                u_r = re[i + j]
                u_i = im[i + j]
                v_r = re[i + j + half] * wr - im[i + j + half] * wi
                v_i = re[i + j + half] * wi + im[i + j + half] * wr
                re[i + j] = u_r + v_r
                im[i + j] = u_i + v_i
                re[i + j + half] = u_r - v_r
                im[i + j + half] = u_i - v_i
                next_wr = wr * wlen_r - wi * wlen_i
                wi = wr * wlen_i + wi * wlen_r
                wr = next_wr
        length <<= 1


def _ifft(re: np.ndarray, im: np.ndarray) -> None:
    im *= -1.0
    _fft(re, im)
    n = re.shape[0]
    re /= n
    im *= -1.0 / n


def apply_frequency_filter(arr: np.ndarray, fs: float, opts: dict) -> np.ndarray:
    low = max(0.0, float(opts.get("low") or 0))
    high = max(0.0, float(opts.get("high") or 0))
    notch = opts.get("notch") in ("50", "60")
    if not low and (not high) and (not notch):
        return np.asarray(arr, dtype=np.float32)
    arr = np.asarray(arr, dtype=np.float64)
    n = arr.shape[0]
    pad = min(n, max(1, int(round(fs))))
    size = _next_pow2(2 * pad + n)
    re = np.zeros(size, dtype=np.float64)
    im = np.zeros(size, dtype=np.float64)
    for i in range(pad):
        re[i] = arr[min(pad - 1 - i, n - 1)]
    re[pad : pad + n] = arr
    for i in range(pad):
        re[pad + n + i] = arr[max(n - 1 - i, 0)]
    _fft(re, im)
    bin_hz = fs / size
    half = size // 2
    for k in range(half + 1):
        g = filter_gain(k * bin_hz, fs, opts)
        if g != 1.0:
            re[k] *= g
            im[k] *= g
            if 0 < k < half:
                re[size - k] *= g
                im[size - k] *= g
    _ifft(re, im)
    return re[pad : pad + n].astype(np.float32)
