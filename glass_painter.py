"""Phase 2: Model-Based Actor-Critic RL Painter (LocalPeak Painter Brain + Frozen Glass Brush + Crystal Ball).

Implements the exact 2-beat Model-Based Actor-Critic loop with a frozen differentiable Neural Renderer
(inspired by 'Learning to Paint', Huang et al., ICCV 2019), engineered for razor-sharp laptop-CPU painting:
  - LocalPeakPainter (Actor):
      * Zero color-destroying GroupNorm/BatchNorm (preserves exact absolute RGB & dark cypress tones!).
      * Bounded learned spatial attention refines the dark-aware error map to snap onto ONE hotspot (cx, cy).
      * Differentiable F.grid_sample zooms a crisp 16x16 brush-tip eye ([Canvas, Target, Diff, 3x Diff, LocalXY])
        centered directly on (cx, cy), scaled smoothly with physical brush_scale (broad flat -> fine-liner).
      * Predicts 1 curved tapered brushstroke [x0, y0, x1, y1, x2, y2, r0, r1, r, g, b, alpha] per step.
  - CrystalBallCritic (Future-Error RL Planner):
      * Predicts discounted remaining canvas error E(C_t) >= 0 via exact 1-step Bellman targets:
          E_target(C_t) = (1 - gamma) * L(C_{t+1}) + gamma * E_target_net(C_{t+1})
      * Eliminates the 90% gradient cancellation of naive delta-reward critics!
  - Part 1: Paint real 30-step coarse-to-fine episodes -> record receipts in Memory Notebook.
  - Beat 1: Train ONLY Crystal Ball against real Bellman targets.
  - Beat 2: Lock Crystal Ball + Glass Brush -> minimize immediate + Crystal Ball future error,
            flowing exact calculus gradients backward through BOTH frozen networks into Painter Brain ONLY!
  - Inference: Unclipped global Pillow rendering + overlapping & dark-aware error-guided sliding windows
    so 256x256 paintings have ZERO tile-grid seams!
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from env import compute_ssim
from neural_renderer import GlassBrushNet, composite_stroke_batch


def build_unit_grid(h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous pixel-center coordinates in [0, 1] for spatial peak localization."""
    xs = (torch.arange(w, dtype=torch.float32) + 0.5) / w
    ys = (torch.arange(h, dtype=torch.float32) + 0.5) / h
    gx = xs.view(1, 1, 1, w).expand(1, 1, h, w).contiguous()
    gy = ys.view(1, 1, h, 1).expand(1, 1, h, w).contiguous()
    return gx, gy


def dark_weight_map(target: torch.Tensor) -> torch.Tensor:
    """Gentle Weber-Fechner dark weighting (0.75..2.0) so dark cypress veins aren't ignored."""
    luma = 0.299 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.114 * target[:, 2:3]
    mean_l = luma.mean(dim=(2, 3), keepdim=True)
    return torch.clamp((mean_l + 0.25) / (luma + 0.25), 0.75, 2.00)


def diff_ssim_map(canvas: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fast exact differentiable 7x7 Structural Similarity (SSIM) averaged per sample -> shape (B,)."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(canvas, kernel_size=7, stride=1, padding=3)
    mu_y = F.avg_pool2d(target, kernel_size=7, stride=1, padding=3)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = (F.avg_pool2d(canvas * canvas, kernel_size=7, stride=1, padding=3) - mu_x2).clamp(min=0.0)
    sig_y2 = (F.avg_pool2d(target * target, kernel_size=7, stride=1, padding=3) - mu_y2).clamp(min=0.0)
    sig_xy = F.avg_pool2d(canvas * target, kernel_size=7, stride=1, padding=3) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return (num / den).mean(dim=(1, 2, 3))


def perceptual_canvas_loss(canvas: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable dark-aware perceptual + Structural Similarity (SSIM) loss, scaled x10 -> shape (B,)."""
    w_dark = dark_weight_map(target)
    diff = canvas - target
    l1 = (w_dark * diff.abs()).mean(dim=(1, 2, 3))
    rmse = (w_dark * diff.pow(2)).mean(dim=(1, 2, 3)).add(1e-6).sqrt()

    dx_c = canvas[:, :, :, 1:] - canvas[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_c = canvas[:, :, 1:, :] - canvas[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    edge = 0.5 * ((dx_c - dx_t).abs().mean(dim=(1, 2, 3)) + (dy_c - dy_t).abs().mean(dim=(1, 2, 3)))

    ssim_loss = 1.0 - diff_ssim_map(canvas, target)
    return (0.36 * l1 + 0.22 * rmse + 0.16 * edge + 0.26 * ssim_loss) * 10.0


class ColorSafeResBlock(nn.Module):
    """Residual conv block WITHOUT spatial mean-subtraction normalization (preserves exact RGB colors!)."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1)
        self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride) if (stride != 1 or c_in != c_out) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.conv1(x), inplace=True)
        h = self.conv2(h)
        return F.silu(h + self.skip(x), inplace=True)


class LocalPeakPainter(nn.Module):
    """Translation-equivariant Brush-Eye Painter Brain (NO color-killing GroupNorm!)."""

    def __init__(self) -> None:
        super().__init__()
        # Lightweight global context + bounded attention peak refiner
        self.global_enc = nn.Sequential(
            nn.Conv2d(10, 24, kernel_size=3, stride=2, padding=1), nn.SiLU(inplace=True),  # 32x32
            ColorSafeResBlock(24, 32, stride=2),                                           # 16x16
            ColorSafeResBlock(32, 32, stride=1),                                           # 16x16
        )
        self.attn_conv = nn.Conv2d(32, 1, kernel_size=1)
        nn.init.zeros_(self.attn_conv.weight)
        nn.init.zeros_(self.attn_conv.bias)

        # Crisp 16x16 local brush-tip eye: [Canvas(3), Target(3), Diff(3), 3xDiff(3), LocalXY(2)] = 14 ch
        self.local_enc = nn.Sequential(
            ColorSafeResBlock(14, 48, stride=1),   # 16x16
            ColorSafeResBlock(48, 64, stride=2),   # 8x8
            ColorSafeResBlock(64, 96, stride=2),   # 4x4
            ColorSafeResBlock(96, 112, stride=2),  # 2x2
            nn.Flatten(),                          # 448
        )

        # Decoder MLP: local(448) + global_at_peak(32) + [cx, cy, bs, err_lvl](4) = 484
        self.head = nn.Sequential(
            nn.Linear(448 + 32 + 4, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 144),
            nn.SiLU(inplace=True),
            nn.Linear(144, 12),
        )

        # 100% rotationally symmetric zero-mean geometry init (zero U-hook bias — strokes stretch freely at any angle!)
        with torch.no_grad():
            last = self.head[-1]
            nn.init.normal_(last.weight, mean=0.0, std=0.03)
            b = torch.zeros(12)
            b[6], b[7] = -0.2, -0.2  # clean medium-crisp starting radius
            b[11] = 0.65             # solid starting opacity
            last.bias.copy_(b)

        gx, gy = build_unit_grid(16, 16)
        self.register_buffer("gx16", gx)
        self.register_buffer("gy16", gy)

        ly = torch.linspace(-1.0, 1.0, 16).view(1, 16, 1).expand(1, 16, 16).contiguous()
        lx = torch.linspace(-1.0, 1.0, 16).view(1, 1, 16).expand(1, 16, 16).contiguous()
        self.register_buffer("lx16", lx)
        self.register_buffer("ly16", ly)
        self.register_buffer("local_xy", torch.stack([lx, ly], dim=1))  # (1, 2, 16, 16)

    def forward(
        self,
        canvas: torch.Tensor,
        target: torch.Tensor,
        brush_scale: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Returns 1 curved tapered brushstroke action (B, 12) in [0, 1]."""
        b = canvas.shape[0]
        diff = target - canvas
        w_dark = dark_weight_map(target)
        err = w_dark * diff.abs().mean(dim=1, keepdim=True)
        b_plane = brush_scale.view(b, 1, 1, 1).expand(b, 1, 64, 64)

        g16 = self.global_enc(torch.cat([canvas, target, diff, b_plane], dim=1))  # (B, 32, 16, 16)

        # Bounded learned refinement (+/-1.5) over normalized 16x16 dark-aware error map!
        err16 = F.avg_pool2d(err, kernel_size=4, stride=4)
        err16_norm = err16 / err16.amax(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        logits = 8.0 * err16_norm + 1.5 * torch.tanh(self.attn_conv(g16))

        # Straight-Through Top-1 Spatial Peak: forward snaps cleanly onto ONE error hotspot, backward flows smoothly!
        attn_soft = F.softmax(logits.view(b, -1) * 2.5, dim=1)
        idx = attn_soft.argmax(dim=1, keepdim=True)
        attn_hard = torch.zeros_like(attn_soft).scatter_(1, idx, 1.0)
        attn = (attn_hard - attn_soft.detach() + attn_soft).view(b, 1, 16, 16)

        cx = (attn * self.gx16).sum(dim=(2, 3))  # (B, 1)
        cy = (attn * self.gy16).sum(dim=(2, 3))  # (B, 1)

        # Local 16x16 brush eye centered on (cx, cy):
        #   bs=0.0 -> half_win=0.12 (~15x15px native 1:1 fine detail!)
        #   bs=1.0 -> half_win=0.48 (~61x61px broad composition!)
        bs_v = brush_scale.view(b, 1, 1)
        half_win = 0.12 + 0.36 * bs_v
        sx = (cx.view(b, 1, 1) + self.lx16 * half_win) * 2.0 - 1.0
        sy = (cy.view(b, 1, 1) + self.ly16 * half_win) * 2.0 - 1.0
        grid = torch.stack([sx, sy], dim=-1)  # (B, 16, 16, 2)

        diff3x = torch.clamp(diff * 3.0, -1.0, 1.0)
        raw12 = torch.cat([canvas, target, diff, diff3x], dim=1)
        local_vis = F.grid_sample(raw12, grid, mode="bilinear", padding_mode="border", align_corners=False)
        local_in = torch.cat([local_vis, self.local_xy.expand(b, -1, -1, -1)], dim=1)  # (B, 14, 16, 16)

        f_loc = self.local_enc(local_in)          # (B, 320)
        f_g = (attn * g16).sum(dim=(2, 3))        # (B, 32)
        err_lvl = err.mean(dim=(2, 3))            # (B, 1)
        bs_1 = brush_scale.view(b, 1)             # (B, 1)

        raw = self.head(torch.cat([f_loc, f_g, cx, cy, bs_1, err_lvl], dim=1))

        # Scale-invariant 1-to-1 eye-to-stroke reach (tanh output maps directly to exact pixel in the 16x16 eye!)
        reach = 0.90 * (0.12 + 0.36 * bs_1)
        max_r = 0.04 + 0.96 * (bs_1 ** 2.0)

        raw_coords = torch.cat([
            cx + torch.tanh(raw[:, 0:1]) * reach,
            cy + torch.tanh(raw[:, 1:2]) * reach,
            cx + torch.tanh(raw[:, 2:3]) * reach * 0.85,
            cy + torch.tanh(raw[:, 3:4]) * reach * 0.85,
            cx + torch.tanh(raw[:, 4:5]) * reach,
            cy + torch.tanh(raw[:, 5:6]) * reach,
        ], dim=1)
        oob_pen = (F.relu(raw_coords - 0.995).pow(2) + F.relu(0.005 - raw_coords).pow(2)).mean(dim=1)
        coords = raw_coords.clamp(0.005, 0.995)

        radii = torch.sigmoid(raw[:, 6:8]) * max_r
        rgba = torch.sigmoid(raw[:, 8:12])
        act = torch.cat([coords, radii, rgba], dim=1)
        if return_aux:
            return act, oob_pen
        return act


class CrystalBallCritic(nn.Module):
    """Future-Error RL Planner Critic (GroupNorm-free!): predicts discounted future error E(C_t) >= 0."""

    def __init__(self) -> None:
        super().__init__()
        # 12 channels: [Canvas(3), Target(3), Diff(3), DarkErr(1), BrushScale(1), RemFrac(1)]
        self.net = nn.Sequential(
            nn.Conv2d(12, 24, kernel_size=3, stride=2, padding=1), nn.SiLU(inplace=True),  # 32x32
            ColorSafeResBlock(24, 36, stride=2),                                           # 16x16
            ColorSafeResBlock(36, 56, stride=2),                                           # 8x8
            ColorSafeResBlock(56, 72, stride=2),                                           # 4x4
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(72 * 4 * 4, 160),
            nn.SiLU(inplace=True),
            nn.Linear(160, 1),
        )

    def forward(
        self,
        canvas: torch.Tensor,
        target: torch.Tensor,
        brush_scale: torch.Tensor,
        rem_frac: torch.Tensor,
    ) -> torch.Tensor:
        b, _, h, w = canvas.shape
        diff = target - canvas
        err = dark_weight_map(target) * diff.abs().mean(dim=1, keepdim=True)
        bs_p = brush_scale.view(b, 1, 1, 1).expand(b, 1, h, w)
        rm_p = rem_frac.view(b, 1, 1, 1).expand(b, 1, h, w)
        x = torch.cat([canvas, target, diff, err, bs_p, rm_p], dim=1)
        return F.softplus(self.head(self.net(x)).squeeze(-1))


class MemoryNotebook:
    """Compact CPU Replay Buffer storing real episode receipts."""

    def __init__(self, capacity: int = 12288) -> None:
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.c_t = torch.empty((capacity, 3, 64, 64), dtype=torch.uint8)
        self.targ = torch.empty((capacity, 3, 64, 64), dtype=torch.uint8)
        self.c_next = torch.empty((capacity, 3, 64, 64), dtype=torch.uint8)
        self.bs_t = torch.empty((capacity,), dtype=torch.float32)
        self.bs_next = torch.empty((capacity,), dtype=torch.float32)
        self.rem_t = torch.empty((capacity,), dtype=torch.float32)
        self.rem_next = torch.empty((capacity,), dtype=torch.float32)
        self.loss_next = torch.empty((capacity,), dtype=torch.float32)
        self.done = torch.empty((capacity,), dtype=torch.float32)

    def add_batch(
        self,
        c_t: torch.Tensor,
        targ: torch.Tensor,
        bs_t: torch.Tensor,
        rem_t: torch.Tensor,
        loss_next: torch.Tensor,
        c_next: torch.Tensor,
        bs_next: torch.Tensor,
        rem_next: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        n = c_t.shape[0]
        c_u8 = (c_t.clamp(0, 1) * 255.0).round().to(torch.uint8)
        t_u8 = (targ.clamp(0, 1) * 255.0).round().to(torch.uint8)
        cn_u8 = (c_next.clamp(0, 1) * 255.0).round().to(torch.uint8)
        for i in range(n):
            idx = self.ptr
            self.c_t[idx] = c_u8[i]
            self.targ[idx] = t_u8[i]
            self.c_next[idx] = cn_u8[i]
            self.bs_t[idx] = bs_t[i]
            self.bs_next[idx] = bs_next[i]
            self.rem_t[idx] = rem_t[i]
            self.rem_next[idx] = rem_next[i]
            self.loss_next[idx] = loss_next[i]
            self.done[idx] = done[i]
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,))
        return (
            self.c_t[idx].float().div_(255.0),
            self.targ[idx].float().div_(255.0),
            self.bs_t[idx],
            self.rem_t[idx],
            self.loss_next[idx],
            self.c_next[idx].float().div_(255.0),
            self.bs_next[idx],
            self.rem_next[idx],
            self.done[idx],
        )

    def sample_recent_canvases(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (n,))
        return self.c_next[idx].float().div_(255.0), self.targ[idx].float().div_(255.0)


def generate_procedural_scene(rng: np.random.Generator, size: int = 64) -> np.ndarray:
    """Fast procedural target (gradients, curved arcs, moons, sharp silhouettes) for universal visual skill."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / (size - 1)
    c1 = rng.uniform(0.03, 0.95, size=(1, 1, 3)).astype(np.float32)
    c2 = rng.uniform(0.03, 0.95, size=(1, 1, 3)).astype(np.float32)
    ang = float(rng.uniform(0, 2 * math.pi))
    t = np.clip(0.5 + 0.65 * ((xx - 0.5) * math.cos(ang) + (yy - 0.5) * math.sin(ang)), 0.0, 1.0)[:, :, None]
    arr = c1 * (1.0 - t) + c2 * t
    im = Image.fromarray(np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8), "RGB")
    dr = ImageDraw.Draw(im)

    n_shapes = int(rng.integers(5, 11))
    for _ in range(n_shapes):
        col = tuple(int(v) for v in rng.integers(8, 248, size=3))
        kind = int(rng.integers(0, 3))
        if kind == 0:
            cx, cy = float(rng.uniform(4, size - 4)), float(rng.uniform(4, size - 4))
            rad = float(rng.uniform(1.8, 15.0))
            dr.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=col)
        elif kind == 1:
            pts = [(float(rng.uniform(0, size)), float(rng.uniform(0, size))) for _ in range(3)]
            w = int(rng.integers(1, 10))
            poly = []
            for i in range(13):
                s = i / 12.0
                oms = 1.0 - s
                bx = oms * oms * pts[0][0] + 2 * oms * s * pts[1][0] + s * s * pts[2][0]
                by = oms * oms * pts[0][1] + 2 * oms * s * pts[1][1] + s * s * pts[2][1]
                poly.append((bx, by))
            dr.line(poly, fill=col, width=w, joint="curve")
        else:
            pts = [(float(rng.uniform(0, size)), float(rng.uniform(0, size))) for _ in range(3)]
            dr.polygon(pts, fill=col)
    return np.asarray(im, dtype=np.float32) / 255.0


class DiverseCropSampler:
    """Multi-scale crop sampler; when starry_only=True uses 100% raw unmodified Starry Night crops (zero augs/synthetic)."""

    def __init__(self, image_path: Path, seed: int = 42, starry_only: bool = False) -> None:
        self.rng = np.random.default_rng(seed)
        self.starry_only = starry_only
        with Image.open(image_path) as im:
            self.im256 = im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        self.blur_coarse = self.im256.filter(ImageFilter.GaussianBlur(radius=6.0))
        self.blur_med = self.im256.filter(ImageFilter.GaussianBlur(radius=2.5))
        self.blur_fine = self.im256.filter(ImageFilter.GaussianBlur(radius=1.2))

    def _sample_starry_crop(self, augment: bool) -> tuple[np.ndarray, np.ndarray]:
        u = float(self.rng.random())
        if u < 0.14:
            t_im = self.im256.resize((64, 64), Image.Resampling.LANCZOS)
            c_arr = np.ones((64, 64, 3), dtype=np.float32)
        elif u < 0.36:
            x0, y0 = int(self.rng.integers(0, 129)), int(self.rng.integers(0, 129))
            t_im = self.im256.crop((x0, y0, x0 + 128, y0 + 128)).resize((64, 64), Image.Resampling.LANCZOS)
            if self.rng.random() < 0.55:
                c_arr = np.ones((64, 64, 3), dtype=np.float32)
            else:
                c_im = self.blur_coarse.crop((x0, y0, x0 + 128, y0 + 128)).resize((64, 64), Image.Resampling.BILINEAR)
                c_arr = np.asarray(c_im, dtype=np.float32) / 255.0
        elif u < 0.72:
            if self.rng.random() < 0.22:
                x0, y0 = int(self.rng.integers(0, 96)), int(self.rng.integers(30, 193))
            else:
                x0, y0 = int(self.rng.integers(0, 193)), int(self.rng.integers(0, 193))
            t_im = self.im256.crop((x0, y0, x0 + 64, y0 + 64))
            r_init = float(self.rng.random())
            if r_init < 0.35:
                c_arr = np.ones((64, 64, 3), dtype=np.float32)
            elif r_init < 0.60:
                t_tmp = np.asarray(t_im, dtype=np.float32) / 255.0
                c_arr = np.broadcast_to(t_tmp.mean(axis=(0, 1), keepdims=True), (64, 64, 3)).copy()
            else:
                src = self.blur_med if self.rng.random() < 0.65 else self.blur_coarse
                c_arr = np.asarray(src.crop((x0, y0, x0 + 64, y0 + 64)), dtype=np.float32) / 255.0
        else:
            x0, y0 = int(self.rng.integers(0, 225)), int(self.rng.integers(0, 225))
            t_im = self.im256.crop((x0, y0, x0 + 32, y0 + 32)).resize((64, 64), Image.Resampling.LANCZOS)
            r_init = float(self.rng.random())
            if r_init < 0.30:
                c_arr = np.ones((64, 64, 3), dtype=np.float32)
            elif r_init < 0.55:
                t_tmp = np.asarray(t_im, dtype=np.float32) / 255.0
                c_arr = np.broadcast_to(t_tmp.mean(axis=(0, 1), keepdims=True), (64, 64, 3)).copy()
            else:
                c_im = self.blur_fine.crop((x0, y0, x0 + 32, y0 + 32)).resize((64, 64), Image.Resampling.BILINEAR)
                c_arr = np.asarray(c_im, dtype=np.float32) / 255.0

        t_arr = np.asarray(t_im, dtype=np.float32) / 255.0
        if augment:
            k_rot = int(self.rng.integers(0, 4))
            if k_rot > 0:
                t_arr = np.rot90(t_arr, k_rot).copy()
                c_arr = np.rot90(c_arr, k_rot).copy()
            if self.rng.random() < 0.5:
                t_arr = t_arr[:, ::-1, :].copy()
                c_arr = c_arr[:, ::-1, :].copy()
            if self.rng.random() < 0.45:
                perm = self.rng.permutation(3)
                t_arr = t_arr[:, :, perm].copy()
                if not np.all(c_arr == 1.0):
                    c_arr = c_arr[:, :, perm].copy()
            if self.rng.random() < 0.4:
                scale = self.rng.uniform(0.82, 1.18, size=(1, 1, 3)).astype(np.float32)
                bias = self.rng.uniform(-0.07, 0.07, size=(1, 1, 3)).astype(np.float32)
                t_arr = np.clip(t_arr * scale + bias, 0.0, 1.0)
                if not np.all(c_arr == 1.0):
                    c_arr = np.clip(c_arr * scale + bias, 0.0, 1.0)
        return c_arr, t_arr

    def sample_batch(
        self,
        batch_size: int,
        notebook: MemoryNotebook | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inits, targs = [], []
        for _ in range(batch_size):
            r = float(self.rng.random())
            if notebook is not None and notebook.size >= 256 and r < 0.28:
                c_t, t_t = notebook.sample_recent_canvases(1)
                inits.append(c_t[0].numpy())
                targs.append(t_t[0].numpy())
                continue
            elif self.starry_only:
                c_arr, t_arr = self._sample_starry_crop(augment=False)
            elif r < 0.48:
                t_arr = generate_procedural_scene(self.rng, size=64)
                if self.rng.random() < 0.70:
                    c_arr = np.ones((64, 64, 3), dtype=np.float32)
                else:
                    c_arr = np.broadcast_to(t_arr.mean(axis=(0, 1), keepdims=True), (64, 64, 3)).copy()
            elif r < 0.78:
                c_arr, t_arr = self._sample_starry_crop(augment=True)
            else:
                c_arr, t_arr = self._sample_starry_crop(augment=False)

            inits.append(c_arr.transpose(2, 0, 1))
            targs.append(t_arr.transpose(2, 0, 1))
        return torch.from_numpy(np.stack(inits, axis=0)), torch.from_numpy(np.stack(targs, axis=0))


def composite_pil_stroke_full_canvas(
    canvas_f32: np.ndarray,
    win_x0: int,
    win_y0: int,
    span: int,
    action_12: np.ndarray,
    ss: int = 2,
) -> None:
    """Render 1 REAL anti-aliased Pillow curved brushstroke in GLOBAL canvas coordinates (ZERO tile-edge chopping!)."""
    H, W, _ = canvas_f32.shape
    p = np.clip(np.asarray(action_12, dtype=np.float32), 0.0, 1.0)

    gx0 = win_x0 + float(p[0]) * (span - 1)
    gy0 = win_y0 + float(p[1]) * (span - 1)
    gx1 = win_x0 + float(p[2]) * (span - 1)
    gy1 = win_y0 + float(p[3]) * (span - 1)
    gx2 = win_x0 + float(p[4]) * (span - 1)
    gy2 = win_y0 + float(p[5]) * (span - 1)

    scale = span / 64.0
    min_r = 0.9 * scale
    max_r = (64.0 * 0.148) * scale
    r0 = min_r + float(p[6]) * (max_r - min_r)
    r1 = min_r + float(p[7]) * (max_r - min_r)
    max_rad = max(r0, r1)

    pad = int(math.ceil(max_rad)) + 2
    bx0 = max(0, int(math.floor(min(gx0, gx1, gx2))) - pad)
    by0 = max(0, int(math.floor(min(gy0, gy1, gy2))) - pad)
    bx1 = min(W, int(math.ceil(max(gx0, gx1, gx2))) + pad + 1)
    by1 = min(H, int(math.ceil(max(gy0, gy1, gy2))) + pad + 1)
    bw, bh = bx1 - bx0, by1 - by0
    if bw <= 0 or bh <= 0:
        return

    hi_w, hi_h = bw * ss, bh * ss
    lx0, ly0 = (gx0 - bx0) * ss, (gy0 - by0) * ss
    lx1, ly1 = (gx1 - bx0) * ss, (gy1 - by0) * ss
    lx2, ly2 = (gx2 - bx0) * ss, (gy2 - by0) * ss
    lr0, lr1 = r0 * ss, r1 * ss

    img = Image.new("L", (hi_w, hi_h), 0)
    dr = ImageDraw.Draw(img)
    n_steps = 33
    for i in range(n_steps):
        t = i / (n_steps - 1)
        omt = 1.0 - t
        cx = omt * omt * lx0 + 2.0 * omt * t * lx1 + t * t * lx2
        cy = omt * omt * ly0 + 2.0 * omt * t * ly1 + t * t * ly2
        rad = (omt * lr0 + t * lr1) * (0.85 + 0.15 * math.sin(math.pi * t))
        dr.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=255)

    if ss > 1:
        img = img.resize((bw, bh), Image.Resampling.BILINEAR)
    mask = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
    alpha = 0.15 + 0.80 * float(p[11])
    eff_a = (mask * alpha)[:, :, None]
    rgb = p[8:11].reshape(1, 1, 3)

    patch = canvas_f32[by0:by1, bx0:bx1]
    canvas_f32[by0:by1, bx0:bx1] = patch * (1.0 - eff_a) + rgb * eff_a


def compute_dark_error_map_np(canvas_f32: np.ndarray, targ_f32: np.ndarray) -> np.ndarray:
    luma = 0.299 * targ_f32[:, :, 0] + 0.587 * targ_f32[:, :, 1] + 0.114 * targ_f32[:, :, 2]
    w_dark = np.clip((float(luma.mean()) + 0.25) / (luma + 0.25), 0.75, 2.00)
    return w_dark * np.mean(np.abs(targ_f32 - canvas_f32), axis=2)


def pick_highest_error_window(err_map: np.ndarray, visit_pen: np.ndarray, span: int) -> tuple[int, int]:
    H, W = err_map.shape
    eff = err_map / (1.0 + visit_pen)
    ii = np.pad(eff, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    sums = ii[span:, span:] - ii[:-span, span:] - ii[span:, :-span] + ii[:-span, :-span]
    flat_idx = int(np.argmax(sums))
    y0, x0 = divmod(flat_idx, W - span + 1)
    return int(x0), int(y0)


def _extract_patch_tensor(arr_f32: np.ndarray, x0: int, y0: int, span: int, is_target: bool) -> torch.Tensor:
    crop = arr_f32[y0 : y0 + span, x0 : x0 + span]
    if span != 64:
        im = Image.fromarray(np.clip(np.rint(crop * 255.0), 0, 255).astype(np.uint8), "RGB")
        resamp = Image.Resampling.LANCZOS if is_target else Image.Resampling.BILINEAR
        crop = np.asarray(im.resize((64, 64), resamp), dtype=np.float32) / 255.0
    return torch.from_numpy(crop.transpose(2, 0, 1)).unsqueeze(0)


def paint_image_seamfree(
    painter: LocalPeakPainter,
    image_path: Path,
    canvas_size: int = 256,
    schedule: list[tuple[str, int, int, int, float, float]] | None = None,
    save_gif_path: Path | None = None,
) -> tuple[np.ndarray, dict[str, float], int]:
    """Paint any image coarse-to-fine with ZERO tile seams using REAL unclipped Pillow strokes."""
    painter.eval()
    with Image.open(image_path) as im:
        targ_im = im.convert("RGB").resize((canvas_size, canvas_size), Image.Resampling.LANCZOS)
    targ_f32 = np.asarray(targ_im, dtype=np.float32) / 255.0
    canvas_f32 = np.ones_like(targ_f32, dtype=np.float32)

    if schedule is None:
        # Seamless coarse-to-fine schedule (~5,680 real curved strokes — 8.5x fewer than Exp 24 48k!)
        schedule = [
            ("grid",  256, 256, 80, 1.00, 0.25),   # Pass 1: Whole image broad -> medium (80 st)
            ("grid",  128,  64, 30, 0.70, 0.15),   # Pass 2: Overlapping 3x3 128px (270 st)
            ("grid",   64,  64, 24, 0.50, 0.08),   # Pass 3a: Native 1:1 4x4 (384 st)
            ("grid",   64,  32, 12, 0.35, 0.05),   # Pass 3b: Half-stride seam-killer (588 st)
            ("error",  64,  70, 16, 0.35, 0.00),   # Pass 3c: Error-guided native 64px (1,120 st)
            ("error",  32, 160, 14, 0.30, 0.00),   # Pass 4a: Error-guided fine 32px (2,240 st)
            ("error",  24, 100, 10, 0.22, 0.00),   # Pass 4b: Micro-detail 24px (1,000 st -> cypress veins & stars!)
        ]

    gif_frames = [np.clip(np.rint(canvas_f32 * 255.0), 0, 255).astype(np.uint8)] if save_gif_path else []
    total_strokes = 0

    with torch.no_grad():
        for mode, span, param, n_strokes, bs_hi, bs_lo in schedule:
            if mode == "grid":
                stride = param
                coords = [
                    (x0, y0)
                    for y0 in range(0, canvas_size - span + 1, stride)
                    for x0 in range(0, canvas_size - span + 1, stride)
                ]
                for wi, (x0, y0) in enumerate(coords):
                    t_t = _extract_patch_tensor(targ_f32, x0, y0, span, is_target=True)
                    for st in range(n_strokes):
                        frac = st / max(1, n_strokes - 1)
                        bs_t = torch.tensor([bs_hi + (bs_lo - bs_hi) * frac], dtype=torch.float32)
                        c_t = _extract_patch_tensor(canvas_f32, x0, y0, span, is_target=False)
                        act = painter(c_t, t_t, bs_t)[0].cpu().numpy()
                        composite_pil_stroke_full_canvas(canvas_f32, x0, y0, span, act)
                        total_strokes += 1
                    if save_gif_path is not None and (wi % max(1, len(coords) // 8) == 0 or wi == len(coords) - 1):
                        gif_frames.append(np.clip(np.rint(canvas_f32 * 255.0), 0, 255).astype(np.uint8))
            else:
                num_windows = param
                visit_pen = np.zeros((canvas_size, canvas_size), dtype=np.float32)
                for wi in range(num_windows):
                    err_np = compute_dark_error_map_np(canvas_f32, targ_f32)
                    x0, y0 = pick_highest_error_window(err_np, visit_pen, span)
                    visit_pen *= 0.96
                    m = span // 4
                    visit_pen[y0 + m : y0 + span - m, x0 + m : x0 + span - m] += 1.2
                    t_t = _extract_patch_tensor(targ_f32, x0, y0, span, is_target=True)
                    for st in range(n_strokes):
                        frac = st / max(1, n_strokes - 1)
                        bs_t = torch.tensor([bs_hi + (bs_lo - bs_hi) * frac], dtype=torch.float32)
                        c_t = _extract_patch_tensor(canvas_f32, x0, y0, span, is_target=False)
                        act = painter(c_t, t_t, bs_t)[0].cpu().numpy()
                        composite_pil_stroke_full_canvas(canvas_f32, x0, y0, span, act)
                        total_strokes += 1
                    if save_gif_path is not None and (wi % max(1, num_windows // 10) == 0 or wi == num_windows - 1):
                        gif_frames.append(np.clip(np.rint(canvas_f32 * 255.0), 0, 255).astype(np.uint8))

    out_u8 = np.clip(np.rint(canvas_f32 * 255.0), 0, 255).astype(np.uint8)
    if save_gif_path is not None and gif_frames:
        gif_frames.append(out_u8)
        imageio.mimsave(save_gif_path, gif_frames + [out_u8] * 14, fps=10, loop=0)

    mse = float(np.mean((canvas_f32 - targ_f32) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-10)))
    r2 = float(1.0 - mse / max(1e-6, float(np.mean(np.var(targ_f32, axis=(0, 1))))))
    ssim = compute_ssim(canvas_f32, targ_f32, win_size=7)

    p128 = np.asarray(Image.fromarray(out_u8, "RGB").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    t128 = np.asarray(targ_im.resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ssim128 = compute_ssim(p128, t128, win_size=7)
    r2_128 = float(1.0 - float(np.mean((p128 - t128) ** 2)) / max(1e-6, float(np.mean(np.var(t128, axis=(0, 1))))))

    tluma = 0.299 * targ_f32[:, :, 0] + 0.587 * targ_f32[:, :, 1] + 0.114 * targ_f32[:, :, 2]
    yy, xx = np.mgrid[0:canvas_size, 0:canvas_size]
    cyp = (xx >= 18) & (xx <= 108) & (yy >= 30) & (yy <= 255) & (tluma < 0.28)
    cyp_corr = float(np.corrcoef(targ_f32[cyp].ravel(), canvas_f32[cyp].ravel())[0, 1]) if cyp.sum() > 20 else 0.0

    return out_u8, {
        "ssim": ssim, "r2": r2, "psnr": psnr,
        "ssim128": ssim128, "r2_128": r2_128, "cyp_corr": cyp_corr,
    }, total_strokes


def verify_gradient_isolation(
    painter: LocalPeakPainter,
    critic: CrystalBallCritic,
    glass_brush: GlassBrushNet,
) -> None:
    """Confirm strict padlock rules: GlassBrush & locked Critic get ZERO grads in Beat 2; PainterBrain gets clean grads."""
    c = torch.ones((2, 3, 64, 64))
    t = torch.rand((2, 3, 64, 64))
    bs = torch.tensor([0.5, 0.2])
    bs_n = torch.tensor([0.45, 0.15])
    rem_n = torch.tensor([0.5, 0.5])

    for p in critic.parameters():
        p.requires_grad_(False)
    painter.zero_grad()
    critic.zero_grad()
    glass_brush.zero_grad()

    act, oob = painter(c, t, bs, return_aux=True)
    c_next = composite_stroke_batch(c, act, glass_brush)
    l_now = perceptual_canvas_loss(c_next, t)
    e_fut = critic(c_next, t, bs_n, rem_n)
    loss = (0.7 * l_now + 0.3 * e_fut + 0.05 * oob).mean()
    loss.backward()

    gb_grad = sum(float(p.grad.abs().sum()) for p in glass_brush.parameters() if p.grad is not None)
    cr_grad = sum(float(p.grad.abs().sum()) for p in critic.parameters() if p.grad is not None)
    pa_grad = sum(float(p.grad.abs().sum()) for p in painter.parameters() if p.grad is not None)
    assert gb_grad == 0.0, f"GlassBrush leaked gradients: {gb_grad}"
    assert cr_grad == 0.0, f"Locked CrystalBall leaked gradients: {cr_grad}"
    assert pa_grad > 0.0, "PainterBrain received ZERO gradients!"
    painter.zero_grad()
    for p in critic.parameters():
        p.requires_grad_(True)
    print(f"Gradient Isolation Check PASSED (GlassBrush=0.0, LockedCritic=0.0, PainterBrain={pa_grad:.4f})", flush=True)


def train_glass_rl_painter(
    image_path: Path,
    renderer_path: Path,
    out_dir: Path,
    rounds: int = 800,
    steps_per_ep: int = 28,
    env_batch: int = 8,
    train_batch: int = 32,
    updates_per_round: int = 10,
    gamma: float = 0.85,
    critic_blend_max: float = 0.30,
    seed: int = 42,
    eval_every: int = 100,
    starry_only: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    glass_brush = GlassBrushNet()
    glass_brush.load_state_dict(torch.load(renderer_path, map_location="cpu", weights_only=True))
    glass_brush.eval()
    for p in glass_brush.parameters():
        p.requires_grad_(False)

    painter = LocalPeakPainter()
    critic = CrystalBallCritic()
    target_critic = CrystalBallCritic()
    target_critic.load_state_dict(critic.state_dict())
    for p in target_critic.parameters():
        p.requires_grad_(False)

    verify_gradient_isolation(painter, critic, glass_brush)

    total_updates = rounds * updates_per_round
    opt_actor = torch.optim.Adam(painter.parameters(), lr=6.0e-4)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=7.0e-4)
    sched_actor = torch.optim.lr_scheduler.CosineAnnealingLR(opt_actor, T_max=total_updates, eta_min=8.0e-5)
    sched_critic = torch.optim.lr_scheduler.CosineAnnealingLR(opt_critic, T_max=total_updates, eta_min=1.0e-4)

    sampler = DiverseCropSampler(image_path, seed=seed, starry_only=starry_only)
    notebook = MemoryNotebook(capacity=12288)

    n_a = sum(p.numel() for p in painter.parameters())
    n_c = sum(p.numel() for p in critic.parameters())
    mode_tag = "STARRY-NIGHT-ONLY (zero augs / zero synthetic)" if starry_only else "DIVERSE (augs + procedural + Starry Night)"
    print(f"Data Mode: {mode_tag}", flush=True)
    print(f"LocalPeakPainter: {n_a:,} params | CrystalBallCritic: {n_c:,} params | GlassBrush: FROZEN", flush=True)
    print(f"Training {rounds} rounds x {updates_per_round} updates = {total_updates:,} 2-beat Actor-Critic updates...", flush=True)

    t0 = time.time()
    best_ssim = -1.0
    ckpt_path = out_dir / "painter_brain.pt"

    for rnd in range(1, rounds + 1):
        # === PART 1: PLAY REAL 28-STROKE COARSE-TO-FINE EPISODES & RECORD IN MEMORY NOTEBOOK ===
        painter.eval()
        c_cur, targ = sampler.sample_batch(env_batch, notebook=notebook)
        init_is_blank = (c_cur.mean(dim=(1, 2, 3)) > 0.98)
        bs_start = torch.where(init_is_blank, torch.ones(env_batch), torch.empty(env_batch).uniform_(0.20, 0.65))
        bs_end = torch.where(init_is_blank, torch.full((env_batch,), 0.05), torch.zeros(env_batch))

        noise_std = 0.035 * max(0.05, 1.0 - rnd / rounds)
        with torch.no_grad():
            for st in range(steps_per_ep):
                frac = st / max(1, steps_per_ep - 1)
                frac_n = min(1.0, (st + 1) / max(1, steps_per_ep - 1))
                bs_t = bs_start + (bs_end - bs_start) * frac
                bs_n = bs_start + (bs_end - bs_start) * frac_n
                rem_t = torch.full((env_batch,), (steps_per_ep - st) / steps_per_ep, dtype=torch.float32)
                rem_next = torch.full((env_batch,), (steps_per_ep - st - 1) / steps_per_ep, dtype=torch.float32)

                act = painter(c_cur, targ, bs_t)
                if noise_std > 0:
                    act = torch.clamp(act + torch.randn_like(act) * noise_std, 0.005, 0.995)
                c_next = composite_stroke_batch(c_cur, act, glass_brush)
                loss_next = perceptual_canvas_loss(c_next, targ)
                done_f = torch.full((env_batch,), 1.0 if (st == steps_per_ep - 1) else 0.0, dtype=torch.float32)
                notebook.add_batch(c_cur, targ, bs_t, rem_t, loss_next, c_next, bs_n, rem_next, done_f)
                c_cur = c_next

        if notebook.size < train_batch * 2:
            continue

        # === PART 2 & 3: THE 2-BEAT ACTOR-CRITIC DANCE ===
        painter.train()
        critic.train()
        w_fut = critic_blend_max * min(1.0, rnd / max(1.0, rounds * 0.20))

        c_losses, c_corrs, gains, e_futs = [], [], [], []
        for _ in range(updates_per_round):
            c_t, t_b, bs_t, rem_t, loss_n_real, c_n, bs_n, rem_n, d_b = notebook.sample(train_batch)

            # --- BEAT 1: TRAIN ONLY CRYSTAL BALL ---
            with torch.no_grad():
                e_next_targ = target_critic(c_n, t_b, bs_n, rem_n)
                e_target = (1.0 - gamma) * loss_n_real + gamma * ((1.0 - d_b) * e_next_targ + d_b * loss_n_real)

            e_pred = critic(c_t, t_b, bs_t, rem_t)
            critic_loss = F.smooth_l1_loss(e_pred, e_target, beta=0.25)

            opt_critic.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
            opt_critic.step()
            sched_critic.step()

            c_losses.append(float(critic_loss.item()))
            with torch.no_grad():
                ep_np = e_pred.detach().cpu().numpy()
                et_np = e_target.detach().cpu().numpy()
                if np.std(ep_np) > 1e-6 and np.std(et_np) > 1e-6:
                    c_corrs.append(float(np.corrcoef(ep_np, et_np)[0, 1]))

            # --- BEAT 2: LOCK CRYSTAL BALL + GLASS BRUSH -> UPDATE ONLY PAINTER BRAIN! ---
            for p in critic.parameters():
                p.requires_grad_(False)

            act_pred, oob_pen = painter(c_t, t_b, bs_t, return_aux=True)
            c_pred_next = composite_stroke_batch(c_t, act_pred, glass_brush)
            with torch.no_grad():
                loss_before = perceptual_canvas_loss(c_t, t_b)
            loss_now = perceptual_canvas_loss(c_pred_next, t_b)

            e_future = critic(c_pred_next, t_b, bs_n, rem_n)
            future_term = (1.0 - d_b) * e_future + d_b * loss_now

            # Exogenous brush_scale balancing (zero loophole!) so fine strokes get equal gradient sharpness!
            w_scale = 1.0 / (0.12 + bs_t.pow(1.5))
            w_scale = w_scale / w_scale.mean()

            # Combine exact immediate Glass Brush loss + Crystal Ball future lookahead!
            per_sample_obj = (1.0 - w_fut) * (loss_now - loss_before) + w_fut * (future_term - loss_before) + 0.05 * oob_pen
            actor_loss = (w_scale * per_sample_obj).mean()

            opt_actor.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(painter.parameters(), 2.0)
            opt_actor.step()
            sched_actor.step()

            for p in critic.parameters():
                p.requires_grad_(True)

            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target_critic.parameters()):
                    tp.data.mul_(0.95).add_(p.data, alpha=0.05)

            gains.append(float((loss_before - loss_now).mean().item()))
            e_futs.append(float(e_future.mean().item()))

        if rnd % eval_every == 0 or rnd in (1, 30) or rnd == rounds:
            quick_sched = [
                ("grid",  256, 256, 65, 1.00, 0.20),
                ("grid",  128,  64, 24, 0.70, 0.15),
                ("grid",   64,  64, 20, 0.50, 0.06),
                ("error",  64,  30, 14, 0.35, 0.00),
                ("error",  32,  50, 12, 0.30, 0.00),
            ]
            _, m, n_st = paint_image_seamfree(painter, image_path, canvas_size=256, schedule=quick_sched)
            tag = ""
            if m["ssim"] > best_ssim:
                best_ssim = m["ssim"]
                torch.save(painter.state_dict(), ckpt_path)
                torch.save(critic.state_dict(), out_dir / "crystal_ball.pt")
                tag = " *BEST*"
            corr_s = float(np.mean(c_corrs)) if c_corrs else 0.0
            print(
                f"[Rnd {rnd:3d}/{rounds}] ({time.time() - t0:5.1f}s) | "
                f"critL={np.mean(c_losses):.3f} corr={corr_s:.2f} | gain={np.mean(gains):+.3f} Efut={np.mean(e_futs):.2f} (w={w_fut:.2f}) | "
                f"@256({n_st}st): SSIM={m['ssim']*100:5.1f}% R2={m['r2']*100:5.1f}% PSNR={m['psnr']:5.2f} Cyp={m['cyp_corr']:.3f}{tag}",
                flush=True,
            )

    # Paint full seamless 256x256 Starry Night + GIF + Unseen Sunset + Head-to-Head Showdown Banner!
    painter.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    final_rgb, fm, n_final = paint_image_seamfree(
        painter, image_path, canvas_size=256,
        save_gif_path=out_dir / "starry_256_steps.gif",
    )
    Image.fromarray(final_rgb, "RGB").save(out_dir / "starry_256_final.png")
    print(
        f"\n=== FINAL GLASS BRUSH RL PAINTER ({n_final:,} REAL CURVED STROKES!) ===\n"
        f"  @256px: SSIM={fm['ssim']*100:5.1f}% | R2={fm['r2']*100:5.1f}% | PSNR={fm['psnr']:5.2f} dB | CypCorr={fm['cyp_corr']:.3f}\n"
        f"  @128px: SSIM={fm['ssim128']*100:5.1f}% | R2={fm['r2_128']*100:5.1f}%",
        flush=True,
    )

    sunset_path = BASE_DIR / "assets" / "target.png"
    if sunset_path.is_file():
        s_rgb, sm, sn = paint_image_seamfree(painter, sunset_path, canvas_size=256)
        Image.fromarray(s_rgb, "RGB").save(out_dir / "sunset_zeroshot.png")
        print(
            f"  Zero-shot Unseen Sunset ({sn:,} strokes): "
            f"SSIM={sm['ssim']*100:5.1f}% | R2={sm['r2']*100:5.1f}% | PSNR={sm['psnr']:5.2f} dB",
            flush=True,
        )

    build_showdown_banner(image_path, final_rgb, fm, n_final, out_dir / "head_to_head_vs_exp24.png")


def build_showdown_banner(
    target_path: Path,
    glass_rgb: np.ndarray,
    fm: dict[str, float],
    n_strokes: int,
    save_path: Path,
) -> None:
    im_t = np.asarray(Image.open(target_path).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS))
    exp24_48 = np.asarray(Image.open(BASE_DIR / "outputs/zeroshot_exp24_48k/painting_final.png").convert("RGB"))
    exp24_96 = np.asarray(Image.open(BASE_DIR / "outputs/zeroshot_exp24_96k/painting_final.png").convert("RGB"))

    try:
        fb = ImageFont.truetype("arialbd.ttf", 14)
        fs = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        fb = ImageFont.load_default()
        fs = ImageFont.load_default()

    panels = [
        ("Target (256x256)", "Ground Truth Reference", im_t, (147, 161, 186)),
        ("Exp 24 PPO (48,000 st)", "SSIM 61.2% | R2 83.0% | Cyp 0.721", exp24_48, (96, 165, 250)),
        ("Exp 24 PPO (96,000 st)", "SSIM 66.0% | R2 84.9% | 25.11 dB", exp24_96, (167, 139, 250)),
        (f"Glass Brush RL ({n_strokes:,} st!)", f"SSIM {fm['ssim']*100:.1f}% | R2 {fm['r2']*100:.1f}% | Cyp {fm['cyp_corr']:.3f}", glass_rgb, (52, 211, 153)),
    ]

    pad, hh = 14, 48
    W = pad + len(panels) * (256 + pad)
    H = hh + 256 + 26 + 240 + pad
    ban = Image.new("RGB", (W, H), (13, 17, 25))
    dr = ImageDraw.Draw(ban)
    cx0, cy0, cx1, cy1 = 10, 30, 115, 255

    for i, (t1, t2, arr, col) in enumerate(panels):
        x = pad + i * (256 + pad)
        dr.rectangle([x, 6, x + 256, 9], fill=col)
        dr.text((x + 4, 13), t1, fill=(235, 242, 252), font=fb)
        dr.text((x + 4, 30), t2, fill=col, font=fs)
        ban.paste(Image.fromarray(arr, "RGB"), (x, hh))

        crop = arr[cy0:cy1, cx0:cx1]
        crop_3x = np.clip(crop.astype(np.float32) * 2.8, 0, 255).astype(np.uint8)
        y2 = hh + 256 + 26
        dr.text((x + 4, hh + 256 + 8), "Cypress Raw  |  2.8x Bright", fill=col, font=fs)
        ban.paste(Image.fromarray(crop, "RGB").resize((124, 240), Image.Resampling.NEAREST), (x, y2))
        ban.paste(Image.fromarray(crop_3x, "RGB").resize((124, 240), Image.Resampling.NEAREST), (x + 132, y2))

    ban.save(save_path)
    print(f"Saved head-to-head showdown banner: {save_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Phase 2 LocalPeak Model-Based RL Painter with Frozen Glass Brush + Crystal Ball.")
    parser.add_argument("--image", type=str, default=str(BASE_DIR / "assets" / "starry-night.jpg"))
    parser.add_argument("--renderer", type=str, default=str(BASE_DIR / "checkpoints" / "glass_brush_64.pt"))
    parser.add_argument("--output-dir", type=str, default=str(BASE_DIR / "outputs" / "glass_painter"))
    parser.add_argument("--rounds", type=int, default=800)
    parser.add_argument("--updates-per-round", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--starry-only", action="store_true", help="Train strictly on raw unmodified Starry Night crops (no augs/synthetic).")
    args = parser.parse_args()
    train_glass_rl_painter(
        image_path=Path(args.image),
        renderer_path=Path(args.renderer),
        out_dir=Path(args.output_dir),
        rounds=args.rounds,
        updates_per_round=args.updates_per_round,
        eval_every=args.eval_every,
        seed=args.seed,
        starry_only=args.starry_only,
    )
