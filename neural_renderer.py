"""Phase 1: Differentiable 'Glass Brush' Neural Renderer (64x64 curved tapered Bézier brushstrokes).

Trains a lightweight PyTorch decoder to imitate anti-aliased Pillow curved quadratic Bézier
brushstrokes from 8 geometry parameters [x0, y0, x1, y1, x2, y2, r0, r1] in [0, 1].
Once trained, its weights are frozen forever so exact calculus gradients can pass cleanly
through it into the Painter Brain's stroke parameters.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent


def draw_bezier_stroke_pil(params: np.ndarray, size: int = 64, ss: int = 2) -> np.ndarray:
    """Render an anti-aliased tapered quadratic Bézier stroke mask in [0, 1] via Pillow.

    Args:
        params: Length-8 vector [x0, y0, x1, y1, x2, y2, r0, r1] in [0, 1].
            - (x0, y0), (x1, y1), (x2, y2): start, control, end points on canvas.
            - r0, r1: start and end stroke radii (from ~1px fine-liner to ~9px broad oil stroke).
        size: Output mask resolution (default 64).
        ss: Supersampling factor for crisp anti-aliasing (default 2 -> render at 128, downsample to 64).
    """
    p = np.clip(np.asarray(params, dtype=np.float32), 0.0, 1.0)
    hi = size * ss
    # Keep endpoints comfortably inside canvas while allowing full edge coverage
    x0 = float(p[0]) * (hi - 1)
    y0 = float(p[1]) * (hi - 1)
    x1 = float(p[2]) * (hi - 1)
    y1 = float(p[3]) * (hi - 1)
    x2 = float(p[4]) * (hi - 1)
    y2 = float(p[5]) * (hi - 1)

    # Radius range at native 64px: ~0.9px hairline up to ~9.5px broad sweep
    min_r = 0.9 * ss
    max_r = (size * 0.148) * ss
    r0 = min_r + float(p[6]) * (max_r - min_r)
    r1 = min_r + float(p[7]) * (max_r - min_r)

    img = Image.new("L", (hi, hi), 0)
    draw = ImageDraw.Draw(img)

    # Sample 33 smooth overlapping discs along quadratic Bézier curve so even 1px hairlines are seamless
    n_steps = 33
    for i in range(n_steps):
        t = i / (n_steps - 1)
        omt = 1.0 - t
        bx = omt * omt * x0 + 2.0 * omt * t * x1 + t * t * x2
        by = omt * omt * y0 + 2.0 * omt * t * y1 + t * t * y2
        # Gentle filbert taper: linearly interpolate r0 -> r1 with slight full-body belly
        rad = (omt * r0 + t * r1) * (0.85 + 0.15 * math.sin(math.pi * t))
        draw.ellipse([bx - rad, by - rad, bx + rad, by + rad], fill=255)

    if ss > 1:
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) * (1.0 / 255.0)


class GlassBrushNet(nn.Module):
    """Lightweight differentiable Neural Renderer: 8 geometry params -> 64x64 stroke alpha mask."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(8, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.SiLU(inplace=True),
            nn.Linear(512, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(inplace=True),
            nn.Linear(1024, 16 * 8 * 8),
            nn.SiLU(inplace=True),
        )
        self.dec = nn.Sequential(
            # 8x8 -> 16x16
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.SiLU(inplace=True),
            # 16x16 -> 32x32
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 16 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.SiLU(inplace=True),
            # 32x32 -> 64x64
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(8, 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
        )

    def forward_logits(self, params: torch.Tensor) -> torch.Tensor:
        x = self.fc(params).view(-1, 16, 8, 8)
        return self.dec(x)

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        """Map (B, 8) stroke geometry parameters in [0, 1] to (B, 1, 64, 64) mask in [0, 1]."""
        return torch.sigmoid(self.forward_logits(params))


def composite_stroke_batch(
    canvas: torch.Tensor,
    actions: torch.Tensor,
    renderer: GlassBrushNet,
) -> torch.Tensor:
    """Differentiably paint 1 stroke per batch item onto (B, 3, 64, 64) canvas.

    actions: (B, 12) in [0, 1] -> [x0, y0, x1, y1, x2, y2, r0, r1, r, g, b, alpha]
    """
    geom = actions[:, :8]
    rgb = actions[:, 8:11].view(-1, 3, 1, 1)
    # Opacity in [0.15, 0.95] so strokes can glaze softly or lay bold opaque pigment
    alpha = (0.15 + 0.80 * actions[:, 11:12]).view(-1, 1, 1, 1)
    mask = renderer(geom)  # (B, 1, 64, 64)
    eff_alpha = mask * alpha
    return canvas * (1.0 - eff_alpha) + rgb * eff_alpha


def sample_random_strokes(batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate a diverse batch of random curved Bézier strokes (from 1px hairlines to broad arcs)."""
    params = rng.uniform(0.0, 1.0, size=(batch_size, 8)).astype(np.float32)
    # Ensure rich coverage of fine strokes too (square half of radii so thin strokes are well-represented!)
    half = batch_size // 2
    params[:half, 6:8] = params[:half, 6:8] ** 2
    # Also make 35% of strokes compact/short local strokes so the renderer nails fine details crisply!
    n_short = int(batch_size * 0.35)
    cx = rng.uniform(0.08, 0.92, size=(n_short, 1)).astype(np.float32)
    cy = rng.uniform(0.08, 0.92, size=(n_short, 1)).astype(np.float32)
    span = rng.uniform(0.04, 0.28, size=(n_short, 1)).astype(np.float32)
    params[:n_short, 0:1] = np.clip(cx + rng.uniform(-1.0, 1.0, (n_short, 1)) * span, 0.0, 1.0)
    params[:n_short, 1:2] = np.clip(cy + rng.uniform(-1.0, 1.0, (n_short, 1)) * span, 0.0, 1.0)
    params[:n_short, 2:3] = np.clip(cx + rng.uniform(-1.0, 1.0, (n_short, 1)) * span, 0.0, 1.0)
    params[:n_short, 3:4] = np.clip(cy + rng.uniform(-1.0, 1.0, (n_short, 1)) * span, 0.0, 1.0)
    params[:n_short, 4:5] = np.clip(cx + rng.uniform(-1.0, 1.0, (n_short, 1)) * span, 0.0, 1.0)
    params[:n_short, 5:6] = np.clip(cy + rng.uniform(-1.0, 1.0, (n_short, 1)) * span, 0.0, 1.0)

    masks = np.stack([draw_bezier_stroke_pil(params[i], size=64, ss=2) for i in range(batch_size)], axis=0)
    return params, masks[:, None, :, :]


def save_verification_sheet(
    model: GlassBrushNet,
    out_path: Path,
    seed: int = 123,
) -> tuple[float, float]:
    """Save a crisp visual comparison grid: Real Pillow Brushstrokes vs. Frozen Glass Brush."""
    rng = np.random.default_rng(seed)
    params, gt_masks = sample_random_strokes(16, rng)
    model.eval()
    with torch.no_grad():
        pred_masks = model(torch.from_numpy(params)).cpu().numpy()

    l1 = float(np.mean(np.abs(pred_masks - gt_masks)))
    mse = float(np.mean((pred_masks - gt_masks) ** 2))

    # Build 2x8 paired comparison sheet (Top of each cell: Real Pillow, Bottom: Glass Brush, Diff!)
    cols = 8
    tile = 96
    pad = 10
    header_h = 54
    pair_h = tile * 2 + 24
    W = pad + cols * (tile + pad)
    H = header_h + 2 * (pair_h + pad) + pad
    sheet = Image.new("RGB", (W, H), (13, 17, 25))
    dr = ImageDraw.Draw(sheet)
    try:
        fb = ImageFont.truetype("arialbd.ttf", 15)
        fs = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        fb = ImageFont.load_default()
        fs = ImageFont.load_default()

    dr.text((14, 10), "PHASE 1 VERIFICATION — REAL PILLOW BRUSHSTROKES (TOP) vs. FROZEN GLASS BRUSH NEURAL NET (BOTTOM)", fill=(235, 242, 252), font=fb)
    dr.text((14, 31), f"16 unseen random strokes | Pixel L1 Error: {l1:.4f} | MSE: {mse:.5f} (Weights now FROZEN forever for Phase 2!)", fill=(52, 211, 153), font=fs)

    for idx in range(16):
        row = idx // cols
        col = idx % cols
        x = pad + col * (tile + pad)
        y = header_h + row * (pair_h + pad)

        gt_u8 = np.clip(np.rint(gt_masks[idx, 0] * 255.0), 0, 255).astype(np.uint8)
        pr_u8 = np.clip(np.rint(pred_masks[idx, 0] * 255.0), 0, 255).astype(np.uint8)
        # Tint Real Pillow warm coral-white, Glass Brush emerald-white so the pair is instant to read!
        gt_rgb = np.stack([gt_u8, (gt_u8 * 0.85).astype(np.uint8), (gt_u8 * 0.75).astype(np.uint8)], axis=2)
        pr_rgb = np.stack([(pr_u8 * 0.72).astype(np.uint8), pr_u8, (pr_u8 * 0.88).astype(np.uint8)], axis=2)

        im_gt = Image.fromarray(gt_rgb, "RGB").resize((tile, tile), Image.Resampling.NEAREST)
        im_pr = Image.fromarray(pr_rgb, "RGB").resize((tile, tile), Image.Resampling.NEAREST)
        dr.text((x + 2, y), f"#{idx+1} Real", fill=(248, 113, 113), font=fs)
        sheet.paste(im_gt, (x, y + 14))
        dr.rectangle([x, y + 14, x + tile - 1, y + 14 + tile - 1], outline=(80, 50, 55))
        dr.text((x + 2, y + 14 + tile + 2), "Glass Net", fill=(52, 211, 153), font=fs)
        sheet.paste(im_pr, (x, y + 26 + tile))
        dr.rectangle([x, y + 26 + tile, x + tile - 1, y + 26 + 2 * tile - 1], outline=(40, 90, 75))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return l1, mse


def train_renderer(steps: int = 5000, batch_size: int = 64, lr: float = 1.2e-3, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or (BASE_DIR / "outputs" / "glass_brush")
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = GlassBrushNet()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Training GlassBrushNet ({n_params:,} params) for {steps:,} steps (batch={batch_size})...", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)

    # Pre-generate a clean validation set of 256 unseen random strokes
    val_p, val_m = sample_random_strokes(256, np.random.default_rng(999))
    val_p_t = torch.from_numpy(val_p)
    val_m_t = torch.from_numpy(val_m)

    t0 = time.time()
    best_val = float("inf")
    ckpt_path = out_dir / "glass_brush_64.pt"

    for step in range(1, steps + 1):
        params_np, masks_np = sample_random_strokes(batch_size, rng)
        p_t = torch.from_numpy(params_np)
        m_t = torch.from_numpy(masks_np)

        logits = model.forward_logits(p_t)
        pred = torch.sigmoid(logits)
        # BCEWithLogitsLoss prevents sparse-mask zero collapse; MSE sharpens anti-aliased edges!
        loss = F.binary_cross_entropy_with_logits(logits, m_t) + 2.5 * F.mse_loss(pred, m_t)

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % 500 == 0 or step == 1 or step == steps:
            model.eval()
            with torch.no_grad():
                vp = model(val_p_t)
                val_mse = float(F.mse_loss(vp, val_m_t).item())
                val_l1 = float(F.l1_loss(vp, val_m_t).item())
            model.train()
            tag = ""
            if val_mse < best_val:
                best_val = val_mse
                torch.save(model.state_dict(), ckpt_path)
                tag = " *BEST*"
            print(
                f"  [Step {step:4d}/{steps}] ({time.time() - t0:5.1f}s) | "
                f"train_loss={loss.item():.5f} | val_MSE={val_mse:.5f} | val_L1={val_l1:.4f} | lr={sched.get_last_lr()[0]:.1e}{tag}",
                flush=True,
            )

    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    vis_path = out_dir / "renderer_verification.png"
    l1, mse = save_verification_sheet(model, vis_path)
    print(f"Saved frozen Glass Brush checkpoint: {ckpt_path}", flush=True)
    print(f"Saved verification sheet: {vis_path} (unseen L1={l1:.4f}, MSE={mse:.5f})", flush=True)
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Phase 1 Frozen Glass Brush Neural Renderer (64x64).")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    args = parser.parse_args()
    train_renderer(steps=args.steps, batch_size=args.batch_size, lr=args.lr)
