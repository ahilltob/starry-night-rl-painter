"""Training script and timelapse visualization pipeline for Multi-Triangle RL Painter."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Optional

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from env import TrianglePainterEnv

BASE_DIR = Path(__file__).resolve().parent


def generate_fallback_target(output_path: Path, size: int = 128) -> Path:
    """Generate a high-contrast geometric sunset test image if no target exists."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(img)

    horizon_y = int(round(size * 0.64))

    sky_stops = [
        (0.00, (24, 22, 74)),
        (0.35, (118, 34, 118)),
        (0.72, (232, 92, 42)),
        (1.00, (254, 198, 68)),
    ]
    for y in range(horizon_y):
        t = y / max(1, horizon_y - 1)
        for i in range(len(sky_stops) - 1):
            t0, c0 = sky_stops[i]
            t1, c1 = sky_stops[i + 1]
            if t0 <= t <= t1:
                local_t = (t - t0) / max(1e-6, t1 - t0)
                color = tuple(
                    int(round(c0[c] + (c1[c] - c0[c]) * local_t)) for c in range(3)
                )
                draw.line([(0, y), (size - 1, y)], fill=color)
                break

    cx, cy = size * 0.50, size * 0.42
    halo_r = size * 0.24
    sun_r = size * 0.17
    draw.ellipse(
        [cx - halo_r, cy - halo_r, cx + halo_r, cy + halo_r],
        fill=(255, 168, 58),
    )
    draw.ellipse(
        [cx - sun_r, cy - sun_r, cx + sun_r, cy + sun_r],
        fill=(255, 240, 140),
    )

    draw.polygon(
        [(0, horizon_y), (size * 0.22, size * 0.34), (size * 0.46, horizon_y)],
        fill=(72, 28, 96),
    )
    draw.polygon(
        [(size * 0.48, horizon_y), (size * 0.78, size * 0.30), (size, horizon_y)],
        fill=(64, 24, 92),
    )
    draw.polygon(
        [(-2, horizon_y), (size * 0.14, size * 0.42), (size * 0.34, horizon_y)],
        fill=(18, 44, 68),
    )
    draw.polygon(
        [(size * 0.62, horizon_y), (size * 0.88, size * 0.40), (size + 2, horizon_y)],
        fill=(14, 38, 62),
    )

    water_h = max(1, size - horizon_y)
    for y in range(horizon_y, size):
        t = (y - horizon_y) / max(1, water_h - 1)
        r = int(round(36 * (1.0 - t) + 12 * t))
        g = int(round(98 * (1.0 - t) + 42 * t))
        b = int(round(168 * (1.0 - t) + 104 * t))
        draw.line([(0, y), (size - 1, y)], fill=(r, g, b))

    for idx in range(5):
        y0 = horizon_y + 2 + idx * max(2, water_h // 6)
        half_w = max(2, int(round(size * (0.16 - idx * 0.025))))
        if y0 < size - 1:
            draw.rectangle(
                [
                    int(cx) - half_w,
                    y0,
                    int(cx) + half_w,
                    min(size - 1, y0 + max(1, size // 48)),
                ],
                fill=(255, 214, 92),
            )

    img.save(output_path)
    return output_path


class CoordConvPatchCNN(BaseFeaturesExtractor):
    """Lightweight CoordConv CNN with a center-color skip path for sharp patch painting.

    Concatenates normalized [-1, 1] (x, y) coordinate grids to the input patch so the CNN
    can localize edges and orient brushstrokes precisely, while also passing the central
    patch color/residual summary directly into the projection head to preserve vivid colors.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 192) -> None:
        super().__init__(observation_space, features_dim)
        in_channels, h, w = observation_space.shape

        yy = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(1, 1, h, w)
        xx = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(1, 1, h, w)
        self.register_buffer("coord_grid", torch.cat([xx, yy], dim=1))

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels + 2, 24, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )

        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, in_channels + 2, h, w)).shape[1]

        self._cy0 = max(0, h // 2 - 2)
        self._cy1 = min(h, h // 2 + 2)
        self._cx0 = max(0, w // 2 - 2)
        self._cx1 = min(w, w // 2 + 2)

        self.linear = nn.Sequential(
            nn.Linear(n_flat + in_channels, features_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        coords = self.coord_grid.expand(observations.shape[0], -1, -1, -1)
        spatial = self.cnn(torch.cat([observations, coords], dim=1))
        center_summary = observations[
            :, :, self._cy0 : self._cy1, self._cx0 : self._cx1
        ].mean(dim=(2, 3))
        return self.linear(torch.cat([spatial, center_summary], dim=1))


class ScaleAwarePatchCNN(BaseFeaturesExtractor):
    """Higher-capacity CoordConv CNN with a 3x3 center spatial color grid and scale awareness.

    Preserves exact local color/residual contrasts around the brush center (top/bottom/left/right)
    while encoding normalized zoom level so the actor & critic specialize across coarse washes
    down to 1-pixel micro-details.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 256) -> None:
        super().__init__(observation_space, features_dim)
        in_channels, h, w = observation_space.shape

        yy = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(1, 1, h, w)
        xx = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(1, 1, h, w)
        self.register_buffer("coord_grid", torch.cat([xx, yy], dim=1))

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels + 2, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )

        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, in_channels + 2, h, w)).shape[1]

        # Extract a 3x3 spatial color/residual grid over the central 12x12 region
        self._cy0 = max(0, h // 2 - 6)
        self._cy1 = min(h, h // 2 + 6)
        self._cx0 = max(0, w // 2 - 6)
        self._cx1 = min(w, w // 2 + 6)
        self._color_ch = min(9, in_channels)
        self._has_scale = in_channels >= 10
        extra_dim = self._color_ch * 9 + (1 if self._has_scale else 0)

        self.linear = nn.Sequential(
            nn.Linear(n_flat + extra_dim, features_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        coords = self.coord_grid.expand(observations.shape[0], -1, -1, -1)
        spatial = self.cnn(torch.cat([observations, coords], dim=1))

        center_crop = observations[
            :, : self._color_ch, self._cy0 : self._cy1, self._cx0 : self._cx1
        ]
        center_grid = F.adaptive_avg_pool2d(center_crop, (3, 3)).flatten(start_dim=1)

        if self._has_scale:
            # amax extracts exact zoom level from both uniform scale planes and spatial active-zone reticles
            scale_val = observations[:, 9:10].amax(dim=(2, 3))
            feats = torch.cat([spatial, center_grid, scale_val], dim=1)
        else:
            feats = torch.cat([spatial, center_grid], dim=1)
        return self.linear(feats)


class FastReticlePatchCNN(BaseFeaturesExtractor):
    """CPU-fast CoordConv + 3x3 center color grid + active-reticle scale CNN for SAC.

    Uses lean 24->48->64->64 conv channels (~2.2x faster than ScaleAwarePatchCNN on CPU)
    while retaining the full 3x3 local color/residual summary and active-zone reticle scale.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 192) -> None:
        super().__init__(observation_space, features_dim)
        in_channels, h, w = observation_space.shape

        yy = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(1, 1, h, w)
        xx = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(1, 1, h, w)
        self.register_buffer("coord_grid", torch.cat([xx, yy], dim=1))

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels + 2, 24, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )

        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, in_channels + 2, h, w)).shape[1]

        self._cy0 = max(0, h // 2 - 6)
        self._cy1 = min(h, h // 2 + 6)
        self._cx0 = max(0, w // 2 - 6)
        self._cx1 = min(w, w // 2 + 6)
        self._color_ch = min(9, in_channels)
        self._has_scale = in_channels >= 10
        extra_dim = self._color_ch * 9 + (1 if self._has_scale else 0)

        self.linear = nn.Sequential(
            nn.Linear(n_flat + extra_dim, features_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        coords = self.coord_grid.expand(observations.shape[0], -1, -1, -1)
        spatial = self.cnn(torch.cat([observations, coords], dim=1))
        center_crop = observations[
            :, : self._color_ch, self._cy0 : self._cy1, self._cx0 : self._cx1
        ]
        center_grid = F.adaptive_avg_pool2d(center_crop, (3, 3)).flatten(start_dim=1)
        if self._has_scale:
            scale_val = observations[:, 9:10].amax(dim=(2, 3))
            feats = torch.cat([spatial, center_grid, scale_val], dim=1)
        else:
            feats = torch.cat([spatial, center_grid], dim=1)
        return self.linear(feats)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_candidates = [
        "arialbd.ttf",
        "arial.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
        "segoeui.ttf",
    ]
    for font_name in font_candidates:
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def compose_comparison_frame(
    canvas_rgb: np.ndarray,
    target_rgb: np.ndarray,
    header_text: str,
    left_label: str = "Current Painting",
    right_label: str = "Target Image",
    upscale_size: int = 256,
    resample: Image.Resampling = Image.Resampling.NEAREST,
) -> np.ndarray:
    """Create a side-by-side [Current Painting | Target Image] frame with a text header."""
    divider_w = 4
    header_h = 52
    total_w = upscale_size * 2 + divider_w
    total_h = header_h + upscale_size

    frame = Image.new("RGB", (total_w, total_h), (24, 24, 30))
    draw = ImageDraw.Draw(frame)

    left_img = Image.fromarray(canvas_rgb, mode="RGB").resize(
        (upscale_size, upscale_size), resample
    )
    right_img = Image.fromarray(target_rgb, mode="RGB").resize(
        (upscale_size, upscale_size), resample
    )

    frame.paste(left_img, (0, header_h))
    frame.paste(right_img, (upscale_size + divider_w, header_h))

    draw.rectangle(
        [upscale_size, header_h, upscale_size + divider_w - 1, total_h - 1],
        fill=(48, 48, 58),
    )
    draw.line([(0, header_h - 1), (total_w - 1, header_h - 1)], fill=(64, 64, 76))

    title_font = _load_font(14)
    label_font = _load_font(12)

    draw.text(
        (total_w // 2, 14),
        header_text,
        fill=(242, 244, 248),
        font=title_font,
        anchor="mm",
    )
    draw.text(
        (upscale_size // 2, 38),
        left_label,
        fill=(185, 192, 206),
        font=label_font,
        anchor="mm",
    )
    draw.text(
        (upscale_size + divider_w + upscale_size // 2, 38),
        right_label,
        fill=(185, 192, 206),
        font=label_font,
        anchor="mm",
    )

    return np.asarray(frame, dtype=np.uint8)


def build_snapshot_steps(max_triangles: int, max_frames: int = 64) -> set[int]:
    """Choose smoothly spaced step indices for best_painting_steps.gif."""
    if max_triangles <= max_frames:
        return set(range(1, max_triangles + 1))

    # Dense milestones early where coarse structure forms, then even progression to final step
    early = [
        s
        for s in (1, 2, 4, 6, 8, 10, 14, 18, 24, 30, 40, 50, 65, 80, 100)
        if s < max_triangles
    ]
    remaining_budget = max(10, max_frames - len(early))
    start_lin = (early[-1] + 1) if early else 1
    later = np.linspace(start_lin, max_triangles, remaining_budget, dtype=int).tolist()
    steps = set(early) | set(later) | {1, max_triangles}
    return steps


class TimelapseCallback(BaseCallback):
    """Evaluates policy with honest perceptual metrics (SSIM, R^2, PSNR) and exports GIFs."""

    def __init__(
        self,
        eval_env: TrianglePainterEnv,
        output_dir: Path,
        eval_freq: int = 5000,
        replay_frames: int = 80,
        upscale_size: int = 256,
        resample: Image.Resampling = Image.Resampling.NEAREST,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.eval_env = eval_env
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.eval_freq = max(1, int(eval_freq))
        self.upscale_size = int(upscale_size)
        self.resample = resample
        self.snapshot_steps = build_snapshot_steps(
            eval_env.max_triangles, max_frames=max(10, int(replay_frames))
        )

        self.timelapse_frames: list[np.ndarray] = []
        self.best_step_frames: list[np.ndarray] = []
        self.best_final_frame: Optional[np.ndarray] = None
        self.best_loss: float = float("inf")
        self.best_metrics: dict[str, float] = {}
        self.best_timestep: int = 0
        self.eval_history: list[dict[str, float]] = []

        self._next_eval_timestep: int = self.eval_freq
        self._last_eval_timestep: int = -1

        self.best_model_base_path = self.output_dir / "best_model"
        self.best_model_zip_path = self.output_dir / "best_model.zip"
        self.timelapse_gif_path = self.output_dir / "learning_timelapse.gif"
        self.best_steps_gif_path = self.output_dir / "best_painting_steps.gif"
        self.best_png_path = self.output_dir / "best_painting_comparison.png"

    def _run_evaluation(self, timestep: int) -> None:
        """Run 1 deterministic episode, record honest SSIM/R^2/PSNR, and checkpoint best."""
        obs, _ = self.eval_env.reset(seed=0)
        terminated = False
        truncated = False
        step_snapshots: list[tuple[int, np.ndarray, float, float]] = []
        eval_actions: list[np.ndarray] = []

        while not (terminated or truncated):
            action, _ = self.model.predict(obs, deterministic=True)
            eval_actions.append(np.asarray(action, dtype=np.float32))
            obs, _, terminated, truncated, info = self.eval_env.step(action)
            step_idx = int(info["step"])
            if step_idx in self.snapshot_steps:
                snap_metrics = (
                    info if terminated else self.eval_env.evaluate_canvas()
                )
                step_snapshots.append(
                    (
                        step_idx,
                        self.eval_env.canvas_rgb.copy(),
                        float(snap_metrics["ssim"]),
                        float(snap_metrics["psnr"]),
                    )
                )

        metrics = self.eval_env.evaluate_canvas()
        ssim_pct = metrics["ssim"] * 100.0
        r2_pct = metrics["r2"] * 100.0
        psnr = metrics["psnr"]
        perc_loss = metrics["perceptual_loss"]

        header = (
            f"Step: {timestep:,} | SSIM: {ssim_pct:.1f}% | "
            f"R2: {r2_pct:.1f}% | PSNR: {psnr:.1f} dB"
        )
        is_brush = self.eval_env.brush_style != "triangle"
        unit_short = "strokes" if is_brush else "tri"
        unit_title = "Stroke" if is_brush else "Triangle"
        style_tag = (
            "Bristle Brush"
            if self.eval_env.brush_style == "bristle-brush"
            else ("Curved Brush" if is_brush else "Painting")
        )
        timelapse_frame = compose_comparison_frame(
            canvas_rgb=self.eval_env.canvas_rgb,
            target_rgb=self.eval_env.target_rgb,
            header_text=header,
            left_label=f"{style_tag} ({self.eval_env.max_triangles:,} {unit_short})",
            right_label="Target Image",
            upscale_size=self.upscale_size,
            resample=self.resample,
        )
        self.timelapse_frames.append(timelapse_frame)

        record = {"timestep": float(timestep), **metrics}
        self.eval_history.append(record)
        self._last_eval_timestep = timestep

        # Rank checkpoints by lowest honest full-image composite perceptual loss
        is_new_best = perc_loss < self.best_loss
        if is_new_best:
            self.best_loss = perc_loss
            self.best_metrics = dict(metrics)
            self.best_timestep = timestep
            self.best_final_frame = timelapse_frame
            self.best_step_frames = [
                compose_comparison_frame(
                    canvas_rgb=snap_rgb,
                    target_rgb=self.eval_env.target_rgb,
                    header_text=(
                        f"{unit_title} {s_idx:,}/{self.eval_env.max_triangles:,} | "
                        f"SSIM: {s_ssim * 100.0:.1f}% | PSNR: {s_psnr:.1f} dB"
                    ),
                    left_label=f"{unit_title} {s_idx:,} / {self.eval_env.max_triangles:,}",
                    right_label="Target Image",
                    upscale_size=self.upscale_size,
                    resample=self.resample,
                )
                for (s_idx, snap_rgb, s_ssim, s_psnr) in step_snapshots
            ]
            self.model.save(str(self.best_model_base_path))

        if self.verbose > 0:
            tag = " *NEW BEST*" if is_new_best else ""
            slider_str = ""
            if eval_actions:
                act_arr = np.asarray(eval_actions, dtype=np.float32)
                if getattr(self.eval_env, "smooth_actions", False):
                    act_arr = np.tanh(2.5 * np.clip(act_arr, -1.0, 1.0))
                slider_str = (
                    f" | len={act_arr[:, 2].mean():+.2f}(±{act_arr[:, 2].std():.2f})"
                    f" thk={act_arr[:, 3].mean():+.2f}(±{act_arr[:, 3].std():.2f})"
                    f" |bend|={np.abs(act_arr[:, 6]).mean():.2f}"
                    f" alpha={act_arr[:, 10].mean():+.2f}(±{act_arr[:, 10].std():.2f})"
                )
            print(
                f"[Eval @ {timestep:>7,}] "
                f"SSIM: {ssim_pct:5.1f}% | "
                f"R2: {r2_pct:6.1f}% | "
                f"PSNR: {psnr:5.2f} dB | "
                f"Loss: {perc_loss:.4f}{slider_str}{tag}",
                flush=True,
            )

    def _on_training_start(self) -> None:
        self._run_evaluation(timestep=0)
        self._next_eval_timestep = self.eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next_eval_timestep:
            self._run_evaluation(timestep=self.num_timesteps)
            while self._next_eval_timestep <= self.num_timesteps:
                self._next_eval_timestep += self.eval_freq
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self._last_eval_timestep:
            self._run_evaluation(timestep=self.num_timesteps)

        if not self.best_model_zip_path.is_file():
            self.model.save(str(self.best_model_base_path))
        self.model.save(str(self.output_dir / "final_model"))

        if self.timelapse_frames:
            frame_ms = max(140, min(450, int(10_000 / len(self.timelapse_frames))))
            durations = [frame_ms] * len(self.timelapse_frames)
            durations[-1] = 2000
            imageio.mimsave(
                self.timelapse_gif_path,
                self.timelapse_frames,
                duration=durations,
                loop=0,
            )

        if self.best_step_frames:
            step_ms = max(80, min(180, int(8_000 / len(self.best_step_frames))))
            step_durations = [step_ms] * len(self.best_step_frames)
            step_durations[-1] = 2000
            imageio.mimsave(
                self.best_steps_gif_path,
                self.best_step_frames,
                duration=step_durations,
                loop=0,
            )

        if self.best_final_frame is not None:
            Image.fromarray(self.best_final_frame, mode="RGB").save(self.best_png_path)

        if self.verbose > 0 and self.best_metrics:
            print("\n=== Training Complete ===", flush=True)
            print(
                f"Best painting @ timestep {self.best_timestep:,}: "
                f"SSIM={self.best_metrics['ssim'] * 100.0:.1f}%, "
                f"R2={self.best_metrics['r2'] * 100.0:.1f}%, "
                f"PSNR={self.best_metrics['psnr']:.2f} dB, "
                f"PerceptualLoss={self.best_metrics['perceptual_loss']:.4f}",
                flush=True,
            )
            print(f"Saved timelapse GIF : {self.timelapse_gif_path}", flush=True)
            print(f"Saved best steps GIF: {self.best_steps_gif_path}", flush=True)
            print(f"Saved comparison PNG: {self.best_png_path}", flush=True)
            print(f"Saved best model    : {self.best_model_zip_path}", flush=True)


def make_env(
    target_image_path: Path,
    canvas_size: int,
    obs_size: int,
    max_triangles: int,
    min_brush_radius: Optional[float],
    brush_style: str,
    include_scale_channel: bool,
    visit_penalty: float,
    fine_pad: int,
    min_obs_crop: int,
    sharp_upscale: bool,
    factor36_boxes: bool,
    alpha_min: float,
    residual_gain: float,
    stroke_bbox_reward: bool,
    reward_area_power: float,
    reward_squash: bool,
    smooth_actions: bool,
    background: str,
    color_mode: str,
    seed: int,
    rank: int,
) -> Callable[[], Monitor]:
    def _init() -> Monitor:
        env = TrianglePainterEnv(
            target_image_path=target_image_path,
            canvas_size=canvas_size,
            obs_size=obs_size,
            max_triangles=max_triangles,
            min_brush_radius=min_brush_radius,
            brush_style=brush_style,
            include_scale_channel=include_scale_channel,
            visit_penalty=visit_penalty,
            fine_pad=fine_pad,
            min_obs_crop=min_obs_crop,
            sharp_upscale=sharp_upscale,
            factor36_boxes=factor36_boxes,
            alpha_min=alpha_min,
            residual_gain=residual_gain,
            stroke_bbox_reward=stroke_bbox_reward,
            reward_area_power=reward_area_power,
            reward_squash=reward_squash,
            smooth_actions=smooth_actions,
            background=background,
            color_mode=color_mode,
            eval_mode=False,
        )
        env.reset(seed=seed + rank)
        return Monitor(env)

    return _init


def build_vec_env(
    target_image_path: Path,
    canvas_size: int,
    obs_size: int,
    max_triangles: int,
    min_brush_radius: Optional[float],
    brush_style: str,
    include_scale_channel: bool,
    visit_penalty: float,
    fine_pad: int,
    min_obs_crop: int,
    sharp_upscale: bool,
    factor36_boxes: bool,
    alpha_min: float,
    residual_gain: float,
    stroke_bbox_reward: bool,
    reward_area_power: float,
    reward_squash: bool,
    smooth_actions: bool,
    background: str,
    color_mode: str,
    n_envs: int,
    vec_env_type: str,
    seed: int,
) -> VecEnv:
    env_fns = [
        make_env(
            target_image_path=target_image_path,
            canvas_size=canvas_size,
            obs_size=obs_size,
            max_triangles=max_triangles,
            min_brush_radius=min_brush_radius,
            brush_style=brush_style,
            include_scale_channel=include_scale_channel,
            visit_penalty=visit_penalty,
            fine_pad=fine_pad,
            min_obs_crop=min_obs_crop,
            sharp_upscale=sharp_upscale,
            factor36_boxes=factor36_boxes,
            alpha_min=alpha_min,
            residual_gain=residual_gain,
            stroke_bbox_reward=stroke_bbox_reward,
            reward_area_power=reward_area_power,
            reward_squash=reward_squash,
            smooth_actions=smooth_actions,
            background=background,
            color_mode=color_mode,
            seed=seed,
            rank=i,
        )
        for i in range(n_envs)
    ]
    if vec_env_type == "subproc" and n_envs > 1:
        return SubprocVecEnv(env_fns)
    return DummyVecEnv(env_fns)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a CoordConv PPO agent to recreate a target image using "
            "semi-transparent oriented triangles and perceptual SSIM/Edge/L1 loss."
        )
    )
    parser.add_argument(
        "--algo",
        type=str,
        choices=["ppo", "sac"],
        default="ppo",
        help="RL algorithm: 'ppo' (Proximal Policy Optimization) or 'sac' (Soft Actor-Critic).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=["coordconv", "scale-aware"],
        default="scale-aware",
        help="PPO CNN backbone: 'coordconv' (302k Exp 8 champion, 9-ch) or 'scale-aware' (703k, 10-ch).",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=4,
        help="PPO optimization epochs per rollout (default: 4).",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=120_000,
        help="Total training timesteps (default: 120000).",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=str(BASE_DIR / "assets" / "target.png"),
        help="Path to the target image (auto-generates fallback if missing).",
    )
    parser.add_argument(
        "--triangles",
        "--strokes",
        dest="triangles",
        type=int,
        default=1000,
        help="Number of strokes/triangles per episode (default: 1000).",
    )
    parser.add_argument(
        "--brush-style",
        type=str,
        choices=["triangle", "smooth-brush", "bristle-brush"],
        default="triangle",
        help="Stroke primitive: 'triangle', 'smooth-brush' (curved Bézier), or 'bristle-brush' (multi-bristle Bézier).",
    )
    parser.add_argument(
        "--canvas-size",
        type=int,
        default=128,
        help="Square canvas resolution in pixels, divisible by 4 (default: 128).",
    )
    parser.add_argument(
        "--obs-size",
        type=int,
        default=36,
        help="Local attention patch resolution fed to the CNN (default: 36).",
    )
    parser.add_argument(
        "--min-brush-radius",
        type=float,
        default=None,
        help="Optional minimum focus half-size in pixels for fine late-stage strokes (default: ~3.2%% of canvas).",
    )
    parser.add_argument(
        "--visit-penalty",
        type=float,
        default=6.0,
        help="Camera Operator recurring-visit cooldown weight (default: 6.0).",
    )
    parser.add_argument(
        "--fine-pad",
        type=int,
        default=0,
        help="Cooldown tile padding when brush radius <= 4px (0 = Cam v2 1-tile, 1 = Cam v1 3x3-tile).",
    )
    parser.add_argument(
        "--min-obs-crop",
        type=int,
        default=0,
        help="Minimum native-pixel crop size for the Painter Brain's eye (0 = legacy stretch, 36 = native 1:1 context).",
    )
    parser.add_argument(
        "--sharp-upscale",
        action="store_true",
        help="Use NEAREST resampling when upscaling small patches (< obs_size) instead of BILINEAR.",
    )
    parser.add_argument(
        "--factor36-boxes",
        action="store_true",
        help="Snap spotlight box sizes to exact integer factors/multiples of obs_size (e.g. 216..36..6) using BOX down / NEAREST up.",
    )
    parser.add_argument(
        "--alpha-min",
        type=float,
        default=0.18,
        help="Minimum brush opacity floor (default: 0.18).",
    )
    parser.add_argument(
        "--residual-gain",
        type=float,
        default=0.75,
        help="Multiplier for Signed Difference observation channels 6-8 (default: 0.75; try 2.5 for dark/fine contrast).",
    )
    parser.add_argument(
        "--separate-value-cnn",
        action="store_true",
        help="Use a separate CNN features extractor for the PPO Value Function (share_features_extractor=False) so value MSE never corrupts the Actor CNN.",
    )
    parser.add_argument(
        "--stroke-bbox-reward",
        action="store_true",
        help="Grade per-step perceptual loss strictly inside the stroke's tight bounding box (+1px border) instead of the full spotlight box.",
    )
    parser.add_argument(
        "--reward-area-power",
        type=float,
        default=0.0,
        help="Divide full-box reward by (painted_fraction ** power): 0.0=full-box (default), 1.0=pure changed-pixel mean (Option A), 0.5=sqrt coverage-weighted changed pixels (Option B).",
    )
    parser.add_argument(
        "--include-scale-channel",
        action="store_true",
        help="Include the 10th normalized log-scale observation channel even with --arch coordconv.",
    )
    parser.add_argument(
        "--reward-squash",
        action="store_true",
        help="Apply monotonic arcsinh compression to per-stroke rewards to stabilize SAC's squared-error Art Critic.",
    )
    parser.add_argument(
        "--smooth-actions",
        action="store_true",
        help="Map PPO outputs smoothly via tanh(2.5*raw) with a gentle tail spring past |raw|>0.70 to prevent dead clip walls.",
    )
    parser.add_argument(
        "--background",
        type=str,
        choices=["white", "average"],
        default="white",
        help="Initial episode canvas background (default: white).",
    )
    parser.add_argument(
        "--color-mode",
        type=str,
        choices=["learned", "residual"],
        default="learned",
        help=(
            "'learned': agent predicts full RGB color from scratch (default); "
            "'residual': agent predicts tint offset over optimal brush pigment."
        ),
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="Number of parallel environments (default: 4).",
    )
    parser.add_argument(
        "--vec-env",
        type=str,
        choices=["dummy", "subproc"],
        default="dummy",
        help="Vectorized environment backend (default: dummy).",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=5000,
        help="Evaluation and timelapse snapshot frequency in timesteps (default: 5000).",
    )
    parser.add_argument(
        "--replay-frames",
        type=int,
        default=80,
        help="Maximum frames captured for best_painting_steps.gif (default: 80).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(BASE_DIR / "outputs"),
        help="Directory for output GIFs, PNG, and saved model weights (default: outputs).",
    )
    parser.add_argument(
        "--resample",
        type=str,
        choices=["nearest", "bilinear"],
        default="nearest",
        help="Upscaling filter for 256x256 visualization frames (default: nearest).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional path to a saved SB3 PPO .zip checkpoint to continue training from.",
    )
    parser.add_argument(
        "--lr-start",
        type=float,
        default=None,
        help="Starting learning rate (default: 2.5e-4 fresh, 4.5e-5 when resuming).",
    )
    parser.add_argument(
        "--lr-end",
        type=float,
        default=None,
        help="Ending learning rate for linear decay; set equal to --lr-start for constant LR.",
    )
    parser.add_argument(
        "--resume-min-std",
        type=float,
        default=0.0,
        help="Optional minimum action std floor when resuming PPO for Stage-2 fine-tuning (e.g. 0.235, matches Exp 8).",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=50_000,
        help="SAC replay buffer capacity in transitions (default: 50000).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="SAC minibatch size for Critic and Actor updates (default: 128).",
    )
    parser.add_argument(
        "--train-freq",
        type=int,
        default=1,
        help="SAC environment steps per parallel env between gradient update bursts (default: 1).",
    )
    parser.add_argument(
        "--gradient-steps",
        type=int,
        default=1,
        help="SAC gradient updates per training burst (default: 1).",
    )
    parser.add_argument(
        "--learning-starts",
        type=int,
        default=1000,
        help="SAC warmup random steps before gradient updates begin (default: 1000).",
    )
    parser.add_argument(
        "--ent-coef",
        type=str,
        default="auto_0.03",
        help="SAC entropy temperature ('auto_0.03' or numeric float, default: auto_0.03).",
    )
    parser.add_argument(
        "--target-entropy",
        type=str,
        default="-14.0",
        help="SAC target entropy ('auto' or numeric float, default: -14.0 for crisp 11D control).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def main(args: Optional[argparse.Namespace] = None) -> None:
    if args is None:
        args = parse_args()

    target_path = Path(args.image)
    if not target_path.is_file():
        print(
            f"Target image '{target_path}' not found. "
            f"Generating fallback {args.canvas_size}x{args.canvas_size} geometric sunset...",
            flush=True,
        )
        generate_fallback_target(target_path, size=args.canvas_size)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    resample_mode = (
        Image.Resampling.NEAREST
        if args.resample == "nearest"
        else Image.Resampling.BILINEAR
    )

    include_scale_ch = (
        args.algo == "sac"
        or args.arch == "scale-aware"
        or args.include_scale_channel
    )

    vec_env = build_vec_env(
        target_image_path=target_path,
        canvas_size=args.canvas_size,
        obs_size=args.obs_size,
        max_triangles=args.triangles,
        min_brush_radius=args.min_brush_radius,
        brush_style=args.brush_style,
        include_scale_channel=include_scale_ch,
        visit_penalty=args.visit_penalty,
        fine_pad=args.fine_pad,
        min_obs_crop=args.min_obs_crop,
        sharp_upscale=args.sharp_upscale,
        factor36_boxes=args.factor36_boxes,
        alpha_min=args.alpha_min,
        residual_gain=args.residual_gain,
        stroke_bbox_reward=args.stroke_bbox_reward,
        reward_area_power=args.reward_area_power,
        reward_squash=args.reward_squash,
        smooth_actions=args.smooth_actions,
        background=args.background,
        color_mode=args.color_mode,
        n_envs=args.n_envs,
        vec_env_type=args.vec_env,
        seed=args.seed,
    )

    eval_env = TrianglePainterEnv(
        target_image_path=target_path,
        canvas_size=args.canvas_size,
        obs_size=args.obs_size,
        max_triangles=args.triangles,
        min_brush_radius=args.min_brush_radius,
        brush_style=args.brush_style,
        include_scale_channel=include_scale_ch,
        visit_penalty=args.visit_penalty,
        fine_pad=args.fine_pad,
        min_obs_crop=args.min_obs_crop,
        sharp_upscale=args.sharp_upscale,
        factor36_boxes=args.factor36_boxes,
        alpha_min=args.alpha_min,
        residual_gain=args.residual_gain,
        stroke_bbox_reward=args.stroke_bbox_reward,
        reward_area_power=args.reward_area_power,
        reward_squash=args.reward_squash,
        smooth_actions=args.smooth_actions,
        background=args.background,
        color_mode=args.color_mode,
        eval_mode=True,
    )

    algo_cls = SAC if args.algo == "sac" else PPO

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

        default_resume_start = 1.0e-4 if args.algo == "sac" else 4.5e-5
        default_resume_end = 3.0e-5 if args.algo == "sac" else 1.5e-5
        lr_start = args.lr_start if args.lr_start is not None else default_resume_start
        lr_end = args.lr_end if args.lr_end is not None else default_resume_end

        def resume_lr(progress_remaining: float) -> float:
            return lr_end + (lr_start - lr_end) * progress_remaining

        print(
            f"Resuming {args.algo.upper()} from checkpoint: {resume_path} "
            f"(LR schedule: {lr_start:.2e} -> {lr_end:.2e})",
            flush=True,
        )
        model = algo_cls.load(
            str(resume_path),
            env=vec_env,
            device="auto",
            custom_objects={
                "learning_rate": resume_lr,
                "lr_schedule": resume_lr,
            },
        )
        model.lr_schedule = resume_lr
        model.verbose = 1
        if args.algo == "ppo" and args.resume_min_std > 0.0 and hasattr(model.policy, "log_std"):
            min_log_std = float(np.log(args.resume_min_std))
            with torch.no_grad():
                model.policy.log_std.clamp_(min=min_log_std)
            print(f"Clamped resume PPO std floor to >= {args.resume_min_std:.3f}", flush=True)
    elif args.algo == "sac":
        lr_start = args.lr_start if args.lr_start is not None else 4.0e-4
        lr_end = args.lr_end if args.lr_end is not None else 6.0e-5

        def sac_lr_schedule(progress_remaining: float) -> float:
            return lr_end + (lr_start - lr_end) * progress_remaining

        ent_coef_val: str | float = (
            args.ent_coef if args.ent_coef.startswith("auto") else float(args.ent_coef)
        )
        target_ent_val: str | float = (
            args.target_entropy
            if args.target_entropy == "auto"
            else float(args.target_entropy)
        )

        # gamma=0.0 makes SAC's differentiable Q-critic an exact, zero-drift supervised predictor
        # of each stroke's immediate perceptual loss drop, giving smooth gradients into all 11 sliders.
        model = SAC(
            policy="CnnPolicy",
            env=vec_env,
            learning_rate=sac_lr_schedule,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            tau=1.0,
            gamma=0.0,
            train_freq=(args.train_freq, "step"),
            gradient_steps=args.gradient_steps,
            ent_coef=ent_coef_val,
            target_entropy=target_ent_val,
            optimize_memory_usage=True,
            replay_buffer_kwargs={"handle_timeout_termination": False},
            policy_kwargs={
                "features_extractor_class": FastReticlePatchCNN,
                "features_extractor_kwargs": {"features_dim": 192},
                "net_arch": {"pi": [192, 128], "qf": [256, 192]},
                "share_features_extractor": True,
            },
            seed=args.seed,
            verbose=1,
            device="auto",
        )
    else:
        # Compact rollout size (125 * 4 = 500 with 4 envs) aligns cleanly with eval_freq
        # and default timesteps while keeping frequent CPU policy updates.
        n_steps = 125
        rollout_size = n_steps * args.n_envs
        batch_size = next(
            (b for b in (64, 50, 40, 32, 25, 20, 16, 10, 5, 1) if rollout_size % b == 0),
            min(64, rollout_size),
        )
        lr_start = args.lr_start if args.lr_start is not None else 2.5e-4
        lr_end = args.lr_end if args.lr_end is not None else 4.5e-5

        def lr_schedule(progress_remaining: float) -> float:
            return lr_end + (lr_start - lr_end) * progress_remaining

        if args.arch == "coordconv":
            ppo_policy_kwargs = {
                "features_extractor_class": CoordConvPatchCNN,
                "features_extractor_kwargs": {"features_dim": 192},
                "net_arch": {"pi": [192, 96], "vf": [192, 96]},
                "log_std_init": -0.6,
                "share_features_extractor": (not args.separate_value_cnn),
            }
        else:
            ppo_policy_kwargs = {
                "features_extractor_class": ScaleAwarePatchCNN,
                "features_extractor_kwargs": {"features_dim": 256},
                "net_arch": {"pi": [256, 128], "vf": [256, 128]},
                "log_std_init": -0.6,
                "share_features_extractor": (not args.separate_value_cnn),
            }

        # gamma=0.0 gives exact zero-variance contextual bandit credit assignment for each
        # local perceptual loss delta across long multi-thousand-stroke episodes.
        model = PPO(
            policy="CnnPolicy",
            env=vec_env,
            learning_rate=lr_schedule,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=args.n_epochs,
            gamma=0.0,
            clip_range=0.2,
            ent_coef=0.0,
            policy_kwargs=ppo_policy_kwargs,
            seed=args.seed,
            verbose=1,
            device="auto",
        )

    effective_eval_freq = min(args.eval_freq, max(500, args.timesteps // 2))
    callback = TimelapseCallback(
        eval_env=eval_env,
        output_dir=output_dir,
        eval_freq=effective_eval_freq,
        replay_frames=args.replay_frames,
        upscale_size=256,
        resample=resample_mode,
        verbose=1,
    )

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callback,
            reset_num_timesteps=True,
        )
    finally:
        vec_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
