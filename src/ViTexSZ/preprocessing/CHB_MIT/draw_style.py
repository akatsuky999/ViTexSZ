from __future__ import annotations

import numpy as np

BASE_WIDTH = 2048
CHANNEL_HEIGHT = 120
CHANNEL_GAP = 40
TOP_MARGIN = 80
BOTTOM_MARGIN = 80
WINDOW_SEC = 10.0
LINE_WIDTH = 1.2
DEFAULT_SCALE = 200.0
SCALE_FILL_FRACTION = 0.85
SCALE_PERCENTILE = 99.0
SCALE_MIN = 80.0
SCALE_MAX = 2000.0
TRACE_COLORS = (
    (0.1, 0.1, 0.9),
    (0.9, 0.1, 0.1),
    (0.1, 0.6, 0.1),
    (0.6, 0.1, 0.6),
    (0.1, 0.6, 0.6),
    (0.8, 0.5, 0.1),
)


def h5_label_to_str(label) -> str:
    if isinstance(label, (bytes, bytearray, np.bytes_)):
        return bytes(label).decode("utf-8", errors="replace").strip() or "UNKNOWN"
    text = str(label).strip()
    if text.startswith("b'") and text.endswith("'") and (len(text) > 3):
        return text[2:-1]
    if text.startswith('b"') and text.endswith('"') and (len(text) > 3):
        return text[2:-1]
    return text or "UNKNOWN"


def compute_plot_scale(
    signals,
    *,
    fixed_scale: float | None = None,
    fill_fraction: float = SCALE_FILL_FRACTION,
    percentile: float = SCALE_PERCENTILE,
    min_scale: float = SCALE_MIN,
    max_scale: float = SCALE_MAX,
    fallback: float = DEFAULT_SCALE,
) -> float:
    if fixed_scale is not None and fixed_scale > 0:
        return float(fixed_scale)
    chunks = [np.asarray(sig, dtype=np.float64).ravel() for sig in signals if np.asarray(sig).size > 0]
    if not chunks:
        return fallback
    stack = np.concatenate(chunks)
    peak = float(np.percentile(np.abs(stack), percentile))
    if peak <= 0:
        return fallback
    scale = peak / max(fill_fraction, 1e-06)
    return float(np.clip(scale, min_scale, max_scale))


def image_height(n_channels: int) -> int:
    return TOP_MARGIN + n_channels * CHANNEL_HEIGHT + (n_channels - 1) * CHANNEL_GAP + BOTTOM_MARGIN
