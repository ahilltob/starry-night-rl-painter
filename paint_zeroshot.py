"""Zero-Shot Painter for ANY image using our trained Model-Based Glass Brush RL Painter (ZERO retraining!).

Preserves natural aspect ratio (short side = 256, long side rounded to multiple of 16), saves mid-pass
(~5.7k strokes) and high-detail (~15k strokes) PNGs, a step-by-step time-lapse GIF, and a side-by-side
comparison banner with a zoomed detail crop!
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from env import compute_ssim
from glass_painter import (
    LocalPeakPainter,
    composite_pil_stroke_full_canvas,
    compute_dark_error_map_np,
    pick_highest_error_window,
)


def extract_patch_fast(arr_f32: np.ndarray, x0: int, y0: int, span: int) -> torch.Tensor:
    """Fast PyTorch bilinear patch resize to (1, 3, 64, 64) — avoids per-stroke PIL conversion overhead."""
    crop = arr_f32[y0 : y0 + span, x0 : x0 + span]
    t = torch.from_numpy(crop.transpose(2, 0, 1)).unsqueeze(0)
    if span != 64:
        t = F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=False)
    return t


def compute_metrics(canvas_f32: np.ndarray, targ_f32: np.ndarray) -> dict[str, float]:
    mse = float(np.mean((canvas_f32 - targ_f32) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-10)))
    r2 = float(1.0 - mse / max(1e-6, float(np.mean(np.var(targ_f32, axis=(0, 1))))))
    ssim = compute_ssim(canvas_f32, targ_f32, win_size=7)
    return {"ssim": ssim, "r2": r2, "psnr": psnr}


def paint_zeroshot(
    image_path: Path,
    ckpt_path: Path,
    out_dir: Path,
    short_side: int = 256,
    name_prefix: str = "painting",
    zoom_box: tuple[float, float, float, float] = (0.22, 0.24, 0.84, 0.68),
    zoom_label: str = "Close-Up Detail",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    painter = LocalPeakPainter()
    painter.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    painter.eval()

    with Image.open(image_path) as im:
        im = im.convert("RGB")
        orig_w, orig_h = im.size
        if orig_w <= orig_h:
            W = int(round(short_side / 16.0)) * 16
            H = int(round((orig_h / orig_w) * W / 16.0)) * 16
        else:
            H = int(round(short_side / 16.0)) * 16
            W = int(round((orig_w / orig_h) * H / 16.0)) * 16
        targ_im = im.resize((W, H), Image.Resampling.LANCZOS)

    targ_f32 = np.asarray(targ_im, dtype=np.float32) / 255.0
    canvas_f32 = np.ones_like(targ_f32, dtype=np.float32)
    targ_im.save(out_dir / f"{name_prefix}_target.png")
    print(f"Painting {image_path.name} ZERO-SHOT at natural aspect ratio {W}x{H} (from blank white)...", flush=True)

    min_dim = min(W, H)
    area_scale = (W * H) / float(256 * 256)
    p1_span = min(256, min_dim)
    p1_stride = max(32, p1_span // 4)

    # Single cumulative coarse-to-fine schedule scaled cleanly to image area!
    schedule = [
        # Stage A (~5k-6k strokes -> mid snapshot)
        ("grid",  p1_span, p1_stride,  70, 1.00, 0.25),
        ("grid",  min(128, min_dim), 64, 28, 0.70, 0.15),
        ("grid",   64, 64,  22, 0.50, 0.08),
        ("grid",   64, 32,  10, 0.35, 0.05),
        ("error",  64, max(40, int(round(75 * area_scale))),  14, 0.35, 0.00),
        ("error",  32, max(120, int(round(200 * area_scale))), 14, 0.28, 0.00),
        # Stage B (high-detail micro-polish -> ~13k-16k strokes)
        ("error",  24, max(200, int(round(340 * area_scale))), 12, 0.20, 0.00),
        ("error",  16, max(260, int(round(420 * area_scale))), 10, 0.15, 0.00),
    ]
    mid_pass_idx = 5

    gif_frames = [np.clip(np.rint(canvas_f32 * 255.0), 0, 255).astype(np.uint8)]
    total_strokes = 0
    mid_rgb: np.ndarray | None = None
    mid_metrics: dict[str, float] = {}
    mid_strokes = 0
    t0 = time.time()

    with torch.no_grad():
        for pi, (mode, span, param, n_strokes, bs_hi, bs_lo) in enumerate(schedule):
            if mode == "grid":
                stride = param
                ys = list(range(0, H - span + 1, stride))
                xs = list(range(0, W - span + 1, stride))
                if ys[-1] != H - span:
                    ys.append(H - span)
                if xs[-1] != W - span:
                    xs.append(W - span)
                coords = [(x0, y0) for y0 in ys for x0 in xs]
                for wi, (x0, y0) in enumerate(coords):
                    t_t = extract_patch_fast(targ_f32, x0, y0, span)
                    for st in range(n_strokes):
                        frac = st / max(1, n_strokes - 1)
                        bs_t = torch.tensor([bs_hi + (bs_lo - bs_hi) * frac], dtype=torch.float32)
                        c_t = extract_patch_fast(canvas_f32, x0, y0, span)
                        act = painter(c_t, t_t, bs_t)[0].cpu().numpy()
                        composite_pil_stroke_full_canvas(canvas_f32, x0, y0, span, act)
                        total_strokes += 1
                    if wi % max(1, len(coords) // 5) == 0 or wi == len(coords) - 1:
                        gif_frames.append(np.clip(np.rint(canvas_f32 * 255.0), 0, 255).astype(np.uint8))
            else:
                num_windows = param
                visit_pen = np.zeros((H, W), dtype=np.float32)
                for wi in range(num_windows):
                    err_np = compute_dark_error_map_np(canvas_f32, targ_f32)
                    x0, y0 = pick_highest_error_window(err_np, visit_pen, span)
                    visit_pen *= 0.96
                    m = span // 4
                    visit_pen[y0 + m : y0 + span - m, x0 + m : x0 + span - m] += 1.2
                    t_t = extract_patch_fast(targ_f32, x0, y0, span)
                    for st in range(n_strokes):
                        frac = st / max(1, n_strokes - 1)
                        bs_t = torch.tensor([bs_hi + (bs_lo - bs_hi) * frac], dtype=torch.float32)
                        c_t = extract_patch_fast(canvas_f32, x0, y0, span)
                        act = painter(c_t, t_t, bs_t)[0].cpu().numpy()
                        composite_pil_stroke_full_canvas(canvas_f32, x0, y0, span, act)
                        total_strokes += 1
                    if wi % max(1, num_windows // 10) == 0 or wi == num_windows - 1:
                        gif_frames.append(np.clip(np.rint(canvas_f32 * 255.0), 0, 255).astype(np.uint8))

            cur_m = compute_metrics(canvas_f32, targ_f32)
            print(
                f"  [Pass {pi+1}/{len(schedule)} | {mode:5s} {span:3d}px | {total_strokes:6,d} st | {time.time()-t0:5.1f}s] "
                f"SSIM={cur_m['ssim']*100:5.1f}% | R2={cur_m['r2']*100:5.1f}% | PSNR={cur_m['psnr']:5.2f} dB",
                flush=True,
            )

            if pi == mid_pass_idx:
                mid_rgb = np.clip(np.rint(canvas_f32 * 255.0), 0, 255).astype(np.uint8)
                mid_metrics = cur_m
                mid_strokes = total_strokes
                Image.fromarray(mid_rgb, "RGB").save(out_dir / f"{name_prefix}_mid_5k.png")

    final_rgb = np.clip(np.rint(canvas_f32 * 255.0), 0, 255).astype(np.uint8)
    final_metrics = compute_metrics(canvas_f32, targ_f32)
    Image.fromarray(final_rgb, "RGB").save(out_dir / f"{name_prefix}_final_15k.png")

    gif_path = out_dir / f"{name_prefix}_timelapse.gif"
    gif_frames.append(final_rgb)
    imageio.mimsave(gif_path, gif_frames + [final_rgb] * 16, fps=10, loop=0)

    # Also compute half-res SSIM/R2 for apples-to-apples comparison
    hw, hh_half = W // 2, H // 2
    p_half = np.asarray(Image.fromarray(final_rgb, "RGB").resize((hw, hh_half), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    t_half = np.asarray(targ_im.resize((hw, hh_half), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    m_half = compute_metrics(p_half, t_half)

    print(
        f"\n=== ZERO-SHOT RESULT ON {image_path.name} ({W}x{H}) ===\n"
        f"  Mid   ({mid_strokes:,} strokes): SSIM={mid_metrics['ssim']*100:5.1f}% | R2={mid_metrics['r2']*100:5.1f}% | PSNR={mid_metrics['psnr']:5.2f} dB\n"
        f"  Final ({total_strokes:,} strokes): SSIM={final_metrics['ssim']*100:5.1f}% | R2={final_metrics['r2']*100:5.1f}% | PSNR={final_metrics['psnr']:5.2f} dB\n"
        f"  @{hw}x{hh_half}: SSIM={m_half['ssim']*100:5.1f}% | R2={m_half['r2']*100:5.1f}%",
        flush=True,
    )

    # Build 3-column comparison banner with zoomed center-face close-up row!
    assert mid_rgb is not None
    targ_rgb = np.asarray(targ_im, dtype=np.uint8)
    try:
        fb = ImageFont.truetype("arialbd.ttf", 14)
        fs = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        fb = ImageFont.load_default()
        fs = ImageFont.load_default()

    panels = [
        (f"Target ({W}x{H})", "Original Reference (Unseen!)", targ_rgb, (147, 161, 186)),
        (f"Glass Brush RL ({mid_strokes:,} st)", f"SSIM {mid_metrics['ssim']*100:.1f}% | R2 {mid_metrics['r2']*100:.1f}% | {mid_metrics['psnr']:.2f} dB", mid_rgb, (52, 211, 153)),
        (f"Glass Brush RL ({total_strokes:,} st)", f"SSIM {final_metrics['ssim']*100:.1f}% | R2 {final_metrics['r2']*100:.1f}% | {final_metrics['psnr']:.2f} dB", final_rgb, (250, 204, 21)),
    ]

    fx0, fy0 = int(W * zoom_box[0]), int(H * zoom_box[1])
    fx1, fy1 = int(W * zoom_box[2]), int(H * zoom_box[3])
    crop_w, crop_h = max(1, fx1 - fx0), max(1, fy1 - fy0)
    zoom_h = int(round(W * (crop_h / crop_w)))
    zoom_h = max(120, min(260, zoom_h))

    pad, header_h = 14, 48
    ban_w = pad + len(panels) * (W + pad)
    ban_h = header_h + H + 26 + zoom_h + pad
    ban = Image.new("RGB", (ban_w, ban_h), (13, 17, 25))
    dr = ImageDraw.Draw(ban)

    for i, (t1, t2, arr, col) in enumerate(panels):
        x = pad + i * (W + pad)
        dr.rectangle([x, 6, x + W, 9], fill=col)
        dr.text((x + 4, 13), t1, fill=(235, 242, 252), font=fb)
        dr.text((x + 4, 30), t2, fill=col, font=fs)
        ban.paste(Image.fromarray(arr, "RGB"), (x, header_h))

        crop = Image.fromarray(arr[fy0:fy1, fx0:fx1], "RGB").resize((W, zoom_h), Image.Resampling.NEAREST)
        dr.text((x + 4, header_h + H + 8), zoom_label, fill=col, font=fs)
        ban.paste(crop, (x, header_h + H + 26))

    banner_path = out_dir / f"{name_prefix}_comparison.png"
    ban.save(banner_path)
    print(f"Saved comparison banner: {banner_path}", flush=True)
    print(f"Saved time-lapse GIF:    {gif_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zero-shot paint ANY image with our trained Glass Brush RL Painter.")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=str(BASE_DIR / "checkpoints" / "painter_brain_starry_only.pt"))
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--name", type=str, default="painting")
    parser.add_argument("--short-side", type=int, default=256)
    parser.add_argument("--zoom-box", type=float, nargs=4, default=[0.22, 0.24, 0.84, 0.68])
    parser.add_argument("--zoom-label", type=str, default="Close-Up Detail")
    args = parser.parse_args()
    paint_zeroshot(
        image_path=Path(args.image),
        ckpt_path=Path(args.checkpoint),
        out_dir=Path(args.output_dir),
        short_side=args.short_side,
        name_prefix=args.name,
        zoom_box=tuple(args.zoom_box),
        zoom_label=args.zoom_label,
    )
