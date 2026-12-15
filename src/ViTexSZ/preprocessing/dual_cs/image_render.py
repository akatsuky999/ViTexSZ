from __future__ import annotations

import io
import math
from pathlib import Path

import h5py
import numpy as np

from .filters import apply_frequency_filter

TRAINING_COLORS = ["#4455ff", "#ff5b52", "#52ad4b", "#b04fbd", "#4baebb", "#df963b"]


def _label_gutter(labels: list[str], width: int, label_font_px: int) -> int:
    longest = max((len(label) for label in labels), default=4)
    estimated = 18 + longest * label_font_px * 0.58
    return int(max(58, min(220, width * 0.3, estimated)))


def _render_png(data: np.ndarray, config: dict, start_sec: float, end_sec: float) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fs = config["fs"]
    start_i = max(0, min(data.shape[1] - 1, int(math.floor(start_sec * fs))))
    end_i = max(start_i + 1, min(data.shape[1], int(math.ceil(end_sec * fs))))
    segment = data[:, start_i:end_i]
    n_channels = segment.shape[0]
    width = config["width"]
    height = min(8192, max(240, n_channels * config["row_height"] + 28))
    label_font_px = config["label_font_size_px"]
    labels = config["labels"]
    face = "#ffffff"
    dpi = 100
    figure = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=face)
    FigureCanvasAgg(figure)
    top_px, bottom_px = (14, 14)
    left_px = _label_gutter(labels, width, label_font_px)
    right_px = 16
    left = left_px / width
    bottom = bottom_px / height
    plot_width = max(1, width - left_px - right_px) / width
    plot_height = max(1, height - top_px - bottom_px) / height
    axes = figure.add_axes([left, bottom, plot_width, plot_height], facecolor=face)
    axes.patch.set_alpha(1)
    colors = [TRAINING_COLORS[i % len(TRAINING_COLORS)] for i in range(n_channels)]
    sample_count = segment.shape[1]
    stride = max(1, int(math.ceil(sample_count / max(width * 2, 1))))
    times = start_sec + np.arange(0, sample_count, stride, dtype=float) / fs
    stds = np.nanstd(segment, axis=1)
    scale_ref = float(np.nanmedian(stds[stds > 0])) if np.any(stds > 0) else 1.0
    amplitude_scale = 0.32 / max(scale_ref, 1e-12)
    line_width = config["line_width"]
    baselines = np.arange(n_channels - 1, -1, -1, dtype=float)
    for row in range(n_channels):
        signal = np.nan_to_num(segment[row, ::stride], copy=False)
        axes.plot(
            times[: signal.size],
            baselines[row] + signal * amplitude_scale,
            color=colors[row],
            linewidth=line_width,
            solid_joinstyle="round",
            solid_capstyle="round",
        )
    axes.set_xlim(start_sec, max(start_sec + 1 / fs, end_sec))
    axes.set_ylim(-0.5, max(0.5, n_channels - 0.5))
    label_font_size = label_font_px * 72.0 / dpi
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_xticks([])
    axes.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    axes.set_yticks(baselines, labels=labels, fontsize=label_font_size)
    axes.tick_params(axis="y", colors="#272520", length=0, pad=4)
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=dpi, facecolor=figure.get_facecolor(), transparent=False)
    return output.getvalue()


def render_window(data, labels, fs, settings, abnormal_channels=None):
    if (
        data.ndim != 2
        or not data.shape[0]
        or data.shape[1] != len(labels)
        or (not labels)
        or (not math.isfinite(fs))
        or (fs <= 0)
    ):
        raise ValueError(
            "Expected nonempty time-by-channel data, matching labels and a positive sampling rate."
        )
    channels = [apply_frequency_filter(ch, fs, settings["filter"]) for ch in data.T]
    channels = apply_abnormal_channel_fix(channels, labels, abnormal_channels)
    average = np.zeros(data.shape[0], dtype=np.float64)
    for ch in channels:
        average += ch.astype(np.float64)
    average /= len(channels)
    montage = np.stack([(ch.astype(np.float64) - average).astype(np.float32) for ch in channels])
    cfg = {**settings, "labels": [f"{label}-CAR" for label in labels], "fs": fs}
    return _render_png(montage, cfg, 0.0, settings["target_window_sec"])


def run(src_root, dst_root, settings):
    for folder in settings["target_dirs"]:
        for path in sorted(Path(src_root, folder).glob("*/*.h5")):
            with h5py.File(path, "r") as f:
                samples = int(f.attrs.get("valid_samples", f["data"].shape[0]))
                data = np.asarray(f["data"][:samples], dtype=np.float64)
                labels = f["channel_labels"].asstr()[:].tolist()
                fs = float(f.attrs["fs_target"])
                abnormal = (
                    f["abnormal_channels"].asstr()[:].tolist() if "abnormal_channels" in f else None
                )
            png = render_window(data, labels, fs, settings, abnormal)
            target = Path(dst_root) / path.relative_to(src_root).with_suffix(".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(png)


def apply_abnormal_channel_fix(
    channels: list[np.ndarray], labels: list[str], abnormal_channels: list[str] | None
) -> list[np.ndarray]:
    if not abnormal_channels:
        return channels
    abnormal = {str(name).strip() for name in abnormal_channels if str(name).strip()}
    if not abnormal:
        return channels
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    bad_indices = [label_to_idx[name] for name in abnormal if name in label_to_idx]
    if not bad_indices:
        return channels
    good_indices = [i for i in range(len(channels)) if i not in bad_indices]
    if not good_indices:
        raise ValueError("All channels marked abnormal; nothing left for mean replacement.")
    out = [ch.copy() for ch in channels]
    stack = np.stack([channels[i] for i in good_indices], axis=0)
    mean_trace = np.mean(stack, axis=0).astype(np.float32)
    for idx in bad_indices:
        out[idx] = mean_trace.copy()
    return out
