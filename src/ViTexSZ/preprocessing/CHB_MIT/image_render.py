from __future__ import annotations

try:
    import cairo
except ImportError:
    import cairocffi as cairo
import numpy as np

from ViTexSZ.preprocessing.CHB_MIT import draw_style, h5_io


def _stroke_traces(
    ctx: cairo.Context, signals, *, waveform_x0: int, waveform_width: int, current_scale: float
) -> None:
    ctx.set_line_width(draw_style.LINE_WIDTH)
    for i, sig in enumerate(signals):
        sig = np.asarray(sig, dtype=np.float64)
        n_samples = len(sig)
        if n_samples < 2:
            continue
        r, g, b = draw_style.TRACE_COLORS[i % len(draw_style.TRACE_COLORS)]
        ctx.set_source_rgb(r, g, b)
        ratio = n_samples / waveform_width
        y_center = (
            draw_style.TOP_MARGIN
            + i * (draw_style.CHANNEL_HEIGHT + draw_style.CHANNEL_GAP)
            + draw_style.CHANNEL_HEIGHT / 2
        )
        for s in range(n_samples - 1):
            x1 = waveform_x0 + min(int(s / ratio), waveform_width - 1)
            x2 = waveform_x0 + min(int((s + 1) / ratio), waveform_width - 1)
            y1 = y_center - sig[s] / current_scale * (draw_style.CHANNEL_HEIGHT / 2)
            y2 = y_center - sig[s + 1] / current_scale * (draw_style.CHANNEL_HEIGHT / 2)
            ctx.move_to(x1, y1)
            ctx.line_to(x2, y2)
            ctx.stroke()


def draw_eeg_image(signals, out_png: str, canvas_width: int, current_scale: float, **_) -> None:
    if not signals:
        return
    n_channels = len(signals)
    height = draw_style.image_height(n_channels)
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, canvas_width, height)
    ctx = cairo.Context(surface)
    ctx.set_source_rgb(1, 1, 1)
    ctx.paint()
    _stroke_traces(ctx, signals, waveform_x0=0, waveform_width=canvas_width, current_scale=current_scale)
    surface.write_to_png(out_png)


def _parse_scale_mode(raw: str) -> str:
    mode = str(raw or "auto").strip().lower()
    if mode not in {"auto", "fixed"}:
        raise ValueError(f"scale_mode must be auto or fixed, got {raw!r}")
    return mode


def run(src_root, dst_root, settings):
    h5_io.run_batch(
        str(src_root),
        str(dst_root),
        draw_eeg_image,
        scale_mode=_parse_scale_mode(settings["scale_mode"]),
        scale=settings["scale"],
        scale_fill_fraction=settings["scale_fill_fraction"],
    )
