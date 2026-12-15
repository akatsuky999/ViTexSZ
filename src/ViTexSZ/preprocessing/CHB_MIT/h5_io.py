from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, Literal

import h5py
import numpy as np

from ViTexSZ.preprocessing.CHB_MIT import draw_style
from ViTexSZ.utils.io import ensure_dir

ScaleMode = Literal["auto", "fixed"]


def parse_patient_name(fname: str) -> str:
    return fname.split("_")[0]


def _canvas_width_from_h5(
    h5_path: str,
    *,
    valid_samples: int,
    fs_target: float,
    target_window_sec: float,
    window_dur_sec: float,
) -> int:
    stem = os.path.splitext(os.path.basename(h5_path))[0]
    if not stem.endswith("_short"):
        return draw_style.BASE_WIDTH
    if valid_samples > 0 and fs_target > 0:
        valid_dur = valid_samples / fs_target
    else:
        valid_dur = float(window_dur_sec)
    target_window_sec = float(target_window_sec) if target_window_sec > 0 else draw_style.WINDOW_SEC
    if valid_dur < target_window_sec - 1e-06:
        return max(1, int(draw_style.BASE_WIDTH * valid_dur / target_window_sec))
    return draw_style.BASE_WIDTH


def read_window_h5(
    h5_path: str,
    *,
    scale_mode: ScaleMode = "auto",
    scale: float = draw_style.DEFAULT_SCALE,
    scale_fill_fraction: float = draw_style.SCALE_FILL_FRACTION,
) -> tuple[list[np.ndarray], list[str], int, float]:
    with h5py.File(h5_path, "r") as f:
        data = np.asarray(f["data"], dtype=np.float64)
        raw_labels = f["channel_labels"][:]
        channel_labels = [draw_style.h5_label_to_str(lab) for lab in raw_labels]
        valid_samples = int(f.attrs.get("valid_samples", data.shape[0]))
        fs_target = float(f.attrs.get("fs_target", 256.0))
        window_dur_sec = float(
            f.attrs.get("window_dur_sec", valid_samples / fs_target if fs_target > 0 else 0.0)
        )
        target_window_sec = float(f.attrs.get("target_window_sec", draw_style.WINDOW_SEC))
    valid_samples = max(0, min(valid_samples, data.shape[0]))
    signals = [data[:valid_samples, ch] for ch in range(data.shape[1])]
    canvas_width = _canvas_width_from_h5(
        h5_path,
        valid_samples=valid_samples,
        fs_target=fs_target,
        target_window_sec=target_window_sec,
        window_dur_sec=window_dur_sec,
    )
    fixed_scale = scale if scale_mode == "fixed" else None
    plot_scale = draw_style.compute_plot_scale(
        signals, fixed_scale=fixed_scale, fill_fraction=scale_fill_fraction, fallback=scale
    )
    return (signals, channel_labels, canvas_width, plot_scale)


def _iter_h5_jobs(in_dir: str, out_dir: str):
    direct_h5 = [f for f in os.listdir(in_dir) if f.lower().endswith(".h5")]
    if direct_h5:
        for fname in sorted(direct_h5):
            patient_dir = os.path.join(out_dir, parse_patient_name(fname))
            yield (os.path.join(in_dir, fname), patient_dir)
        return
    for patient in sorted(os.listdir(in_dir)):
        patient_in = os.path.join(in_dir, patient)
        if not os.path.isdir(patient_in):
            continue
        patient_out = os.path.join(out_dir, patient)
        for fname in sorted(os.listdir(patient_in)):
            if not fname.lower().endswith(".h5"):
                continue
            yield (os.path.join(patient_in, fname), patient_out)


def process_one_h5(
    h5_path: str,
    out_dir: str,
    draw_fn: Callable[..., None],
    *,
    scale_mode: ScaleMode = "auto",
    scale: float = draw_style.DEFAULT_SCALE,
    scale_fill_fraction: float = draw_style.SCALE_FILL_FRACTION,
    draw_kwargs: dict[str, Any] | None = None,
) -> None:
    signals, channel_labels, canvas_width, plot_scale = read_window_h5(
        h5_path, scale_mode=scale_mode, scale=scale, scale_fill_fraction=scale_fill_fraction
    )
    if not signals:
        return
    fname = os.path.basename(h5_path)
    out_png = os.path.join(out_dir, os.path.splitext(fname)[0] + ".png")
    kwargs = dict(draw_kwargs or {})
    try:
        draw_fn(signals, out_png, canvas_width, plot_scale, channel_labels=channel_labels, **kwargs)
    except TypeError:
        draw_fn(signals, out_png, canvas_width, plot_scale)


def process_folder(
    in_dir: str,
    out_dir: str,
    draw_fn: Callable[..., None],
    *,
    scale_mode: ScaleMode = "auto",
    scale: float = draw_style.DEFAULT_SCALE,
    scale_fill_fraction: float = draw_style.SCALE_FILL_FRACTION,
    draw_kwargs: dict[str, Any] | None = None,
    limit_patient: str | None = None,
) -> None:
    ensure_dir(out_dir)
    for h5_path, patient_dir in _iter_h5_jobs(in_dir, out_dir):
        if limit_patient is not None and os.path.basename(patient_dir) != limit_patient:
            continue
        ensure_dir(patient_dir)
        process_one_h5(
            h5_path,
            patient_dir,
            draw_fn,
            scale_mode=scale_mode,
            scale=scale,
            scale_fill_fraction=scale_fill_fraction,
            draw_kwargs=draw_kwargs,
        )


def run_batch(
    src_root: str,
    dst_root: str,
    draw_fn: Callable[..., None],
    *,
    scale_mode: ScaleMode = "auto",
    scale: float = draw_style.DEFAULT_SCALE,
    scale_fill_fraction: float = draw_style.SCALE_FILL_FRACTION,
    draw_kwargs: dict[str, Any] | None = None,
    limit_patient: str | None = None,
) -> None:
    ensure_dir(dst_root)
    for sub in sorted(os.listdir(src_root)):
        in_dir = os.path.join(src_root, sub)
        if not os.path.isdir(in_dir):
            continue
        print(f"\n[FOLDER] {sub}")
        process_folder(
            in_dir,
            os.path.join(dst_root, sub),
            draw_fn,
            scale_mode=scale_mode,
            scale=scale,
            scale_fill_fraction=scale_fill_fraction,
            draw_kwargs=draw_kwargs,
            limit_patient=limit_patient,
        )
