"""Custom Gymnasium environment for high-detail multi-triangle image painting via RL.

Uses coarse-to-fine error-guided local attention, oriented brushstroke triangle actions,
composite perceptual loss (L1 + RMSE + Edge L1 + SSIM), and honest full-image evaluation
metrics (SSIM, per-channel R^2 variance explained, and PSNR).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter


def compute_ssim(a_f32: np.ndarray, b_f32: np.ndarray, win_size: int = 7) -> float:
    """Compute honest RGB Structural Similarity Index (SSIM) on float32 images in [0, 1]."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    vals: list[float] = []
    for ch in range(3):
        x = a_f32[:, :, ch]
        y = b_f32[:, :, ch]
        ux = uniform_filter(x, size=win_size)
        uy = uniform_filter(y, size=win_size)
        uxx = uniform_filter(x * x, size=win_size)
        uyy = uniform_filter(y * y, size=win_size)
        uxy = uniform_filter(x * y, size=win_size)
        vx = np.maximum(0.0, uxx - ux * ux)
        vy = np.maximum(0.0, uyy - uy * uy)
        vxy = uxy - ux * uy
        num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
        den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
        vals.append(float(np.mean(num / den)))
    return float(np.clip(np.mean(vals), -1.0, 1.0))


def _compute_luma_ssim(
    c_f32: np.ndarray,
    t_luma: np.ndarray,
    ut: np.ndarray,
    vt: np.ndarray,
    win_size: int,
) -> float:
    """Fast luminance SSIM helper using precomputed target mean and variance."""
    c_luma = 0.299 * c_f32[:, :, 0] + 0.587 * c_f32[:, :, 1] + 0.114 * c_f32[:, :, 2]
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    uc = uniform_filter(c_luma, size=win_size)
    ucc = uniform_filter(c_luma * c_luma, size=win_size)
    uct = uniform_filter(c_luma * t_luma, size=win_size)
    vc = np.maximum(0.0, ucc - uc * uc)
    vct = uct - uc * ut
    num = (2.0 * uc * ut + c1) * (2.0 * vct + c2)
    den = (uc * uc + ut * ut + c1) * (vc + vt + c2)
    return float(np.clip(np.mean(num / den), -1.0, 1.0))


def compute_perceptual_loss(canvas_f32: np.ndarray, target_f32: np.ndarray) -> float:
    """Composite perceptual loss combining L1, RMSE, Edge L1, and SSIM dissimilarity."""
    diff = canvas_f32 - target_f32
    l1 = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff) + 1e-8))

    dx_c = canvas_f32[:, 1:, :] - canvas_f32[:, :-1, :]
    dx_t = target_f32[:, 1:, :] - target_f32[:, :-1, :]
    dy_c = canvas_f32[1:, :, :] - canvas_f32[:-1, :, :]
    dy_t = target_f32[1:, :, :] - target_f32[:-1, :, :]
    edge_l1 = 0.5 * (
        float(np.mean(np.abs(dx_c - dx_t))) + float(np.mean(np.abs(dy_c - dy_t)))
    )

    win = min(7, min(canvas_f32.shape[0], canvas_f32.shape[1]))
    if win >= 3:
        ssim_loss = max(0.0, 1.0 - compute_ssim(canvas_f32, target_f32, win_size=win))
    else:
        ssim_loss = l1

    return float(0.35 * l1 + 0.25 * rmse + 0.20 * edge_l1 + 0.20 * ssim_loss)


def compute_patch_loss_pair(
    prev_c: np.ndarray, new_c: np.ndarray, targ: np.ndarray
) -> tuple[float, float]:
    """Compute pre- and post-stroke perceptual loss on a local patch efficiently."""
    # Subsample very large coarse patches (>64px) by 2x for fast CPU reward evaluation
    # while keeping full 1:1 pixel accuracy for all medium and fine detail patches.
    if targ.shape[0] > 64 or targ.shape[1] > 64:
        prev_c = prev_c[::2, ::2]
        new_c = new_c[::2, ::2]
        targ = targ[::2, ::2]

    dx_t = targ[:, 1:, :] - targ[:, :-1, :]
    dy_t = targ[1:, :, :] - targ[:-1, :, :]

    win = min(5, min(targ.shape[0], targ.shape[1]))
    use_ssim = win >= 3
    if use_ssim:
        t_luma = 0.299 * targ[:, :, 0] + 0.587 * targ[:, :, 1] + 0.114 * targ[:, :, 2]
        ut = uniform_filter(t_luma, size=win)
        utt = uniform_filter(t_luma * t_luma, size=win)
        vt = np.maximum(0.0, utt - ut * ut)

    def _single(c: np.ndarray) -> float:
        diff = c - targ
        l1 = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff * diff) + 1e-8))
        dx_c = c[:, 1:, :] - c[:, :-1, :]
        dy_c = c[1:, :, :] - c[:-1, :, :]
        edge_l1 = 0.5 * (
            float(np.mean(np.abs(dx_c - dx_t))) + float(np.mean(np.abs(dy_c - dy_t)))
        )
        if use_ssim:
            ssim_loss = max(0.0, 1.0 - _compute_luma_ssim(c, t_luma, ut, vt, win))
        else:
            ssim_loss = l1
        return float(0.35 * l1 + 0.25 * rmse + 0.20 * edge_l1 + 0.20 * ssim_loss)

    return _single(prev_c), _single(new_c)


class TrianglePainterEnv(gym.Env):
    """RL environment where an agent paints a target image with semi-transparent triangles.

    At each step, a coarse-to-fine error-guided attention window focuses on an area with high
    perceptual residual. The agent observes the stacked 9-channel patch
    ``[canvas_patch, target_patch, signed_residual_patch]`` and outputs an 11D continuous
    oriented brushstroke action:
        ``[cx, cy, scale, aspect, cos_theta, sin_theta, skew, r/dr, g/dg, b/db, alpha]``
    in ``[-1.0, 1.0]``.

    Per-step reward is the local composite perceptual loss reduction
    ``(prev_patch_loss - curr_patch_loss) * 100.0`` combining L1, RMSE, Edge L1, and SSIM,
    making reward scale-invariant from coarse background strokes down to fine details.

    Honest full-image evaluation metrics (``ssim``, ``r2``, ``psnr``, ``l1``, ``mse``,
    ``perceptual_loss``) are computed via :meth:`evaluate_canvas` and returned on terminal
    steps (and on demand).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    ALPHA_MIN = 0.18
    ALPHA_MAX = 0.94
    BRUSH_STYLES = ("triangle", "smooth-brush", "bristle-brush")

    def __init__(
        self,
        target_image_path: str | Path,
        canvas_size: int = 128,
        obs_size: int = 36,
        max_triangles: int = 1000,
        min_brush_radius: Optional[float] = None,
        brush_style: str = "triangle",
        include_scale_channel: bool = True,
        visit_penalty: float = 6.0,
        fine_pad: int = 0,
        min_obs_crop: int = 0,
        sharp_upscale: bool = False,
        factor36_boxes: bool = False,
        alpha_min: float = 0.18,
        residual_gain: float = 0.75,
        stroke_bbox_reward: bool = False,
        reward_area_power: float = 0.0,
        reward_squash: bool = False,
        smooth_actions: bool = False,
        background: str = "white",
        color_mode: str = "learned",
        eval_mode: bool = False,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        if canvas_size < 16 or canvas_size % 4 != 0:
            raise ValueError(
                f"canvas_size must be >= 16 and divisible by 4, got {canvas_size}."
            )
        if obs_size < 16:
            raise ValueError(f"obs_size must be >= 16, got {obs_size}.")
        if max_triangles <= 0:
            raise ValueError(f"max_triangles must be positive, got {max_triangles}.")
        if brush_style not in self.BRUSH_STYLES:
            raise ValueError(
                f"Invalid brush_style '{brush_style}'. Expected one of {self.BRUSH_STYLES}."
            )
        if visit_penalty < 0.0:
            raise ValueError(f"visit_penalty must be >= 0, got {visit_penalty}.")
        if min_obs_crop < 0:
            raise ValueError(f"min_obs_crop must be >= 0, got {min_obs_crop}.")
        if background not in ("white", "average"):
            raise ValueError(
                f"Invalid background '{background}'. Expected 'white' or 'average'."
            )
        if color_mode not in ("learned", "residual"):
            raise ValueError(
                f"Invalid color_mode '{color_mode}'. Expected 'learned' or 'residual'."
            )
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode '{render_mode}'. "
                f"Supported modes: {self.metadata['render_modes']}."
            )

        self.target_image_path = Path(target_image_path)
        if not self.target_image_path.is_file():
            raise FileNotFoundError(
                f"Target image not found at '{self.target_image_path}'."
            )

        self.canvas_size = int(canvas_size)
        self.obs_size = int(obs_size)
        self.max_triangles = int(max_triangles)
        self.min_brush_radius = (
            float(min_brush_radius)
            if min_brush_radius is not None
            else max(3.5, self.canvas_size * 0.032)
        )
        self.brush_style = brush_style
        self.include_scale_channel = bool(include_scale_channel)
        self.visit_penalty = float(visit_penalty)
        self.fine_pad = max(0, int(fine_pad))
        self.min_obs_crop = int(min_obs_crop)
        self.sharp_upscale = bool(sharp_upscale)
        self.factor36_boxes = bool(factor36_boxes)
        min_span_i = max(3, int(round(2.0 * self.min_brush_radius)))
        divisors = [
            d for d in range(min_span_i, self.obs_size + 1)
            if self.obs_size % d == 0 and d <= self.canvas_size
        ]
        multiples = [
            k * self.obs_size
            for k in range(2, (self.canvas_size // self.obs_size) + 1)
            if k * self.obs_size >= min_span_i
        ]
        self._factor36_ladder: tuple[int, ...] = tuple(sorted(set(divisors + multiples)))
        self.alpha_min = float(np.clip(alpha_min, 0.02, self.ALPHA_MAX - 0.05))
        self.residual_gain = float(max(0.1, residual_gain))
        self.stroke_bbox_reward = bool(stroke_bbox_reward)
        self.reward_area_power = float(np.clip(reward_area_power, 0.0, 1.0))
        self.reward_squash = bool(reward_squash)
        self.smooth_actions = bool(smooth_actions)
        self.background = background
        self.color_mode = color_mode
        self.eval_mode = bool(eval_mode)
        self.render_mode = render_mode

        # Load and resize target image to (canvas_size, canvas_size) RGB
        with Image.open(self.target_image_path) as img:
            self.target_image = img.convert("RGB").resize(
                (self.canvas_size, self.canvas_size),
                Image.Resampling.LANCZOS,
            )
        self.target_rgb = np.array(self.target_image, dtype=np.uint8)
        self.target_f32 = self.target_rgb.astype(np.float32) * (1.0 / 255.0)

        # Per-channel variance baseline so a flat mean-color canvas has exactly R^2 = 0.0%
        self.target_channel_var = float(
            max(1e-6, np.mean(np.var(self.target_f32, axis=(0, 1))))
        )

        # Precompute target edge strength map to guide attention toward crisp details
        dx = np.zeros_like(self.target_f32)
        dy = np.zeros_like(self.target_f32)
        dx[:, :-1, :] = self.target_f32[:, 1:, :] - self.target_f32[:, :-1, :]
        dy[:-1, :, :] = self.target_f32[1:, :, :] - self.target_f32[:-1, :, :]
        self.target_edge = np.mean(np.sqrt(dx * dx + dy * dy + 1e-6), axis=2).astype(
            np.float32
        )

        # Resolve initial episode background RGB
        if self.background == "white":
            self._bg_rgb = np.array([255, 255, 255], dtype=np.uint8)
        else:
            self._bg_rgb = np.rint(self.target_rgb.mean(axis=(0, 1))).astype(np.uint8)

        # 10-channel uint8 image observation: [canvas (3), target (3), residual (3), log_scale (1)]
        # (9-channel when include_scale_channel=False for backwards compatibility with older checkpoints)
        obs_channels = 10 if self.include_scale_channel else 9
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.obs_size, self.obs_size, obs_channels),
            dtype=np.uint8,
        )
        # Symmetric [-1, 1] 11D oriented-triangle action space:
        # [cx, cy, scale, aspect, cos_theta, sin_theta, skew, r/dr, g/dg, b/db, alpha]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(11,),
            dtype=np.float32,
        )

        # Episode state
        self._attn_ds = 4
        self._small_n = self.canvas_size // self._attn_ds
        self.canvas_rgb = np.empty((self.canvas_size, self.canvas_size, 3), dtype=np.uint8)
        self.canvas_f32 = np.empty((self.canvas_size, self.canvas_size, 3), dtype=np.float32)
        self.err_map = np.zeros((self.canvas_size, self.canvas_size), dtype=np.float32)
        self._err_small = np.zeros((self._small_n, self._small_n), dtype=np.float32)
        self._visit_small = np.zeros((self._small_n, self._small_n), dtype=np.float32)
        self.step_count: int = 0
        self._cur_radius_f: float = float(self.canvas_size) * 0.44
        self.cur_box: tuple[int, int, int, int] = (0, 0, self.canvas_size, self.canvas_size)
        self._init_episode_state()

    def _init_episode_state(self) -> None:
        self.canvas_rgb[:] = self._bg_rgb
        self.canvas_f32[:] = self.canvas_rgb.astype(np.float32) * (1.0 / 255.0)
        self._update_err_region(0, 0, self.canvas_size, self.canvas_size)
        self._visit_small.fill(0.0)
        self.step_count = 0

    def _brush_radius_float(self) -> float:
        """Exponentially decay focus radius continuously from coarse blocking to sub-2px details."""
        progress = min(1.0, self.step_count / max(1, self.max_triangles - 1))
        max_r = max(8.0, self.canvas_size * 0.44)
        min_r = max(0.75, min(max_r, self.min_brush_radius))
        return float(max_r * ((min_r / max_r) ** progress))

    def _brush_radius(self) -> int:
        return max(1, int(round(self._brush_radius_float())))

    def _update_err_region(self, x0: int, y0: int, x1: int, y1: int) -> None:
        diff = np.mean(
            np.abs(self.canvas_f32[y0:y1, x0:x1] - self.target_f32[y0:y1, x0:x1]),
            axis=2,
        )
        self.err_map[y0:y1, x0:x1] = diff * (1.0 + 0.85 * self.target_edge[y0:y1, x0:x1])

        # Incrementally refresh only affected 4x4 cells in the downsampled attention map
        ds = self._attn_ds
        sx0 = x0 // ds
        sy0 = y0 // ds
        sx1 = (x1 + ds - 1) // ds
        sy1 = (y1 + ds - 1) // ds
        sub_full = self.err_map[sy0 * ds : sy1 * ds, sx0 * ds : sx1 * ds]
        # Mean pooling across each 4x4 tile gives balanced full-canvas coverage without edge tunnel vision
        blocks = sub_full.reshape(sy1 - sy0, ds, sx1 - sx0, ds)
        self._err_small[sy0:sy1, sx0:sx1] = blocks.mean(axis=(1, 3))

    def _select_focus_box(self) -> tuple[int, int, int, int]:
        """Select the next high-error local window using fast 4x downsampled attention."""
        r_f = self._brush_radius_float()
        self._cur_radius_f = r_f
        r_int = max(1, int(round(r_f)))
        ds = self._attn_ds
        small_n = self._small_n

        win_s = max(1, min(9, (r_int // ds) | 1))
        if win_s > 1:
            smoothed = uniform_filter(self._err_small, size=win_s)
        else:
            smoothed = self._err_small
        score_s = smoothed / (1.0 + self.visit_penalty * self._visit_small)

        if self.eval_mode:
            flat_idx = int(np.argmax(score_s))
        else:
            weights = np.maximum(score_s, 1e-6) ** 3
            probs = weights.ravel()
            prob_sum = float(np.sum(probs))
            if prob_sum > 0.0 and np.isfinite(prob_sum):
                probs = probs / prob_sum
                flat_idx = int(self.np_random.choice(probs.size, p=probs))
            else:
                flat_idx = int(self.np_random.integers(0, probs.size))

        sy, sx = divmod(flat_idx, small_n)
        sub = self.err_map[sy * ds : (sy + 1) * ds, sx * ds : (sx + 1) * ds]
        dy_i, dx_i = divmod(int(np.argmax(sub)), ds)
        ay = sy * ds + dy_i
        ax = sx * ds + dx_i

        # Keep observation/loss context at least 3x3 so SSIM and edge gradients stay valid
        if self.factor36_boxes and self._factor36_ladder:
            raw_span = max(3.0, min(float(self.canvas_size), 2.0 * r_f))
            log_raw = math.log(raw_span)
            box_span = min(
                self._factor36_ladder, key=lambda s: abs(math.log(s) - log_raw)
            )
        else:
            box_span = max(3, min(self.canvas_size, int(round(2.0 * r_f))))
        half_box = box_span // 2
        x0 = max(0, min(self.canvas_size - box_span, ax - half_box))
        y0 = max(0, min(self.canvas_size - box_span, ay - half_box))
        x1 = min(self.canvas_size, x0 + box_span)
        y1 = min(self.canvas_size, y0 + box_span)

        # Fast coarse-grid cooldown: fine_pad=0 (Cam v2) cools only 1 tile when r<=4; fine_pad=1 matches Cam v1
        self._visit_small *= 0.985
        pad_s = self.fine_pad if r_int <= 4 else max(1, r_int // (2 * ds))
        self._visit_small[
            max(0, sy - pad_s) : min(small_n, sy + pad_s + 1),
            max(0, sx - pad_s) : min(small_n, sx + pad_s + 1),
        ] += 1.0
        return x0, y0, x1, y1

    def _make_obs(self, box: tuple[int, int, int, int]) -> np.ndarray:
        """Build 10-channel uint8 observation [canvas, target, signed_residual, active_scale_mask]."""
        x0, y0, x1, y1 = box
        pw, ph = x1 - x0, y1 - y0

        if self.min_obs_crop > 0:
            obs_span = min(self.canvas_size, max(self.min_obs_crop, pw, ph))
            cx_b = (x0 + x1) // 2
            cy_b = (y0 + y1) // 2
            ox0 = max(0, min(self.canvas_size - obs_span, cx_b - obs_span // 2))
            oy0 = max(0, min(self.canvas_size - obs_span, cy_b - obs_span // 2))
            ox1 = ox0 + obs_span
            oy1 = oy0 + obs_span
        else:
            ox0, oy0, ox1, oy1 = x0, y0, x1, y1
            obs_span = max(pw, ph)

        ow, oh = ox1 - ox0, oy1 - oy0
        if ow == self.obs_size and oh == self.obs_size:
            # Exact 1:1 native pixels — zero stretching or blurring
            c_arr = self.canvas_rgb[oy0:oy1, ox0:ox1]
            t_arr = self.target_rgb[oy0:oy1, ox0:ox1]
        else:
            if self.factor36_boxes:
                resize_filter = (
                    Image.Resampling.NEAREST
                    if (ow < self.obs_size or oh < self.obs_size)
                    else Image.Resampling.BOX
                )
            else:
                resize_filter = (
                    Image.Resampling.NEAREST
                    if (self.sharp_upscale and (ow < self.obs_size or oh < self.obs_size))
                    else Image.Resampling.BILINEAR
                )
            c_crop = Image.fromarray(self.canvas_rgb[oy0:oy1, ox0:ox1], mode="RGB").resize(
                (self.obs_size, self.obs_size), resize_filter
            )
            t_crop = Image.fromarray(self.target_rgb[oy0:oy1, ox0:ox1], mode="RGB").resize(
                (self.obs_size, self.obs_size), resize_filter
            )
            c_arr = np.asarray(c_crop, dtype=np.uint8)
            t_arr = np.asarray(t_crop, dtype=np.uint8)

        res_arr = np.clip(
            128.0 + (t_arr.astype(np.float32) - c_arr.astype(np.float32)) * self.residual_gain,
            0.0,
            255.0,
        ).astype(np.uint8)
        if not self.include_scale_channel:
            return np.ascontiguousarray(np.concatenate([c_arr, t_arr, res_arr], axis=2))

        # Encode normalized log(brush_radius) so the CNN knows its exact zoom level
        max_r = max(8.0, self.canvas_size * 0.44)
        log_min = math.log(0.75)
        log_max = math.log(max_r)
        scale_norm = float(
            np.clip(
                (math.log(max(0.75, self._cur_radius_f)) - log_min)
                / max(1e-6, log_max - log_min),
                0.0,
                1.0,
            )
        )
        if self.min_obs_crop > 0:
            # Spatial active-zone reticle: lights up cur_box inside the 36x36 native context window
            scale_u8 = int(round(32.0 + 223.0 * scale_norm))
            scale_plane = np.zeros((self.obs_size, self.obs_size, 1), dtype=np.uint8)
            rx0 = max(0, min(self.obs_size - 1, int(round((x0 - ox0) * self.obs_size / ow))))
            ry0 = max(0, min(self.obs_size - 1, int(round((y0 - oy0) * self.obs_size / oh))))
            rx1 = max(rx0 + 1, min(self.obs_size, int(round((x1 - ox0) * self.obs_size / ow))))
            ry1 = max(ry0 + 1, min(self.obs_size, int(round((y1 - oy0) * self.obs_size / oh))))
            scale_plane[ry0:ry1, rx0:rx1, 0] = scale_u8
        else:
            scale_u8 = int(round(scale_norm * 255.0))
            scale_plane = np.full((self.obs_size, self.obs_size, 1), scale_u8, dtype=np.uint8)

        return np.ascontiguousarray(
            np.concatenate([c_arr, t_arr, res_arr, scale_plane], axis=2)
        )

    def _decode_oriented_triangle(
        self, action: np.ndarray, pw: int, ph: int
    ) -> list[tuple[float, float]]:
        """Decode symmetry-free oriented brushstroke parameters into 3 triangle vertices."""
        cx = (0.5 + 0.45 * float(action[0])) * pw
        cy = (0.5 + 0.45 * float(action[1])) * ph
        scale = (0.18 + 0.68 * (0.5 * (float(action[2]) + 1.0))) * (0.5 * max(pw, ph))
        aspect = 0.20 + 0.80 * (0.5 * (float(action[3]) + 1.0))
        theta = math.atan2(float(action[5]), float(action[4]) + 1e-6)
        skew = 0.75 * float(action[6])

        local_pts = [
            (-scale, -scale * aspect * 0.6),
            (scale, -scale * aspect * 0.6),
            (skew * scale, scale * aspect * 1.1),
        ]
        ct, st = math.cos(theta), math.sin(theta)
        return [(cx + lx * ct - ly * st, cy + lx * st + ly * ct) for lx, ly in local_pts]

    def _rasterize_bezier_brush(
        self, action: np.ndarray, pw: int, ph: int, bristle: bool
    ) -> np.ndarray:
        """Render a tapered curved quadratic Bézier brushstroke into a soft [0, 1] mask.

        Action dimensions [0..6] map to symmetry-free brushstroke parameters:
            [cx, cy, length, thickness, cos_theta, sin_theta, curvature]
        """
        cx = (0.5 + 0.45 * float(action[0])) * pw
        cy = (0.5 + 0.45 * float(action[1])) * ph
        u_len = 0.5 * (float(action[2]) + 1.0)
        u_thk = 0.5 * (float(action[3]) + 1.0)
        # Allow strokes to shrink smoothly down to pinpoint dabs even inside larger boxes
        eff_r = min(self._cur_radius_f, 0.5 * max(pw, ph))
        if self.min_brush_radius >= 12.0:
            # Log-spaced length gives generous precision from ~1.8px micro-dabs up to 32px sweeping swirls
            half_len = (0.05 * ((0.90 / 0.05) ** u_len)) * eff_r
        else:
            half_len = (0.12 + 0.78 * u_len) * eff_r
        # Log-spaced thickness gives generous precision across razor-thin hairlines up to broad washes
        thickness_frac = 0.035 * ((0.34 / 0.035) ** u_thk)
        thickness = max(0.45, thickness_frac * half_len)
        theta = math.atan2(float(action[5]), float(action[4]) + 1e-6)
        curvature = 0.90 * float(action[6])

        ct, st = math.cos(theta), math.sin(theta)
        p0x, p0y = cx - half_len * ct, cy - half_len * st
        p2x, p2y = cx + half_len * ct, cy + half_len * st
        p1x = cx - curvature * half_len * st
        p1y = cy + curvature * half_len * ct

        n_pts = 13
        t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
        omt = 1.0 - t

        bx = omt * omt * p0x + 2.0 * omt * t * p1x + t * t * p2x
        by = omt * omt * p0y + 2.0 * omt * t * p1y + t * t * p2y

        mask_img = Image.new("L", (pw, ph), 0)
        draw = ImageDraw.Draw(mask_img)

        # Razor-sharp 1-pixel curved fine-liner & pinpoint dab mode for micro-details
        if thickness < 1.0:
            curve_pts = [(float(bx[i]), float(by[i])) for i in range(n_pts)]
            draw.line(curve_pts, fill=255, width=1, joint="curve")
            if half_len < 0.85:
                px = max(0, min(pw - 1, int(round(cx))))
                py = max(0, min(ph - 1, int(round(cy))))
                draw.point((px, py), fill=255)
            return np.asarray(mask_img, dtype=np.float32) * (1.0 / 255.0)

        # Local unit normals along the Bézier curve for continuous ribbon & parallel bristles
        tx = 2.0 * omt * (p1x - p0x) + 2.0 * t * (p2x - p1x)
        ty = 2.0 * omt * (p1y - p0y) + 2.0 * t * (p2y - p1y)
        tnorm = np.sqrt(tx * tx + ty * ty) + 1e-6
        nx = -ty / tnorm
        ny = tx / tnorm

        # Natural filbert oil-brush pressure profile: slender tips, full body in middle
        taper = 0.42 + 0.58 * np.sin(math.pi * t)
        radii = np.maximum(0.55, thickness * taper)

        # Build continuous smooth tapered ribbon polygon (left edge forward, right edge back)
        lx = bx + nx * radii
        ly = by + ny * radii
        rx = bx - nx * radii
        ry = by - ny * radii
        ribbon_pts = [(float(lx[i]), float(ly[i])) for i in range(n_pts)] + [
            (float(rx[i]), float(ry[i])) for i in range(n_pts - 1, -1, -1)
        ]

        r0, r1 = float(radii[0]), float(radii[-1])
        x0_p, y0_p = float(bx[0]), float(by[0])
        x1_p, y1_p = float(bx[-1]), float(by[-1])

        if bristle and thickness >= 2.0:
            # Soft base under-coat gives cohesive stroke silhouette
            draw.polygon(ribbon_pts, fill=95)
            draw.ellipse([x0_p - r0, y0_p - r0, x0_p + r0, y0_p + r0], fill=95)
            draw.ellipse([x1_p - r1, y1_p - r1, x1_p + r1, y1_p + r1], fill=95)

            # 5 continuous curved parallel bristle strands with realistic stagger & pressure
            strand_w = max(1, int(round(thickness * 0.36)))
            strand_specs = (
                (-0.74, 175, 1, n_pts - 1),
                (-0.37, 230, 0, n_pts),
                (0.00, 255, 0, n_pts),
                (0.37, 225, 0, n_pts),
                (0.74, 170, 1, n_pts - 1),
            )
            for frac, fill_val, i_start, i_end in strand_specs:
                pts = [
                    (
                        float(bx[i] + nx[i] * (frac * float(radii[i]))),
                        float(by[i] + ny[i] * (frac * float(radii[i]))),
                    )
                    for i in range(i_start, i_end)
                ]
                draw.line(pts, fill=fill_val, width=strand_w, joint="curve")
        else:
            # Crisp continuous tapered curved oil brushstroke with rounded entry/exit tips
            draw.polygon(ribbon_pts, fill=255)
            draw.ellipse([x0_p - r0, y0_p - r0, x0_p + r0, y0_p + r0], fill=255)
            draw.ellipse([x1_p - r1, y1_p - r1, x1_p + r1, y1_p + r1], fill=255)

        return np.asarray(mask_img, dtype=np.float32) * (1.0 / 255.0)

    def _rasterize_stroke_mask(
        self, action: np.ndarray, pw: int, ph: int
    ) -> np.ndarray:
        """Rasterize the active brush primitive into a float32 [0, 1] alpha mask."""
        if self.brush_style == "triangle":
            pts = self._decode_oriented_triangle(action, pw, ph)
            mask_img = Image.new("L", (pw, ph), 0)
            ImageDraw.Draw(mask_img).polygon(pts, fill=255)
            return np.asarray(mask_img, dtype=np.float32) * (1.0 / 255.0)
        return self._rasterize_bezier_brush(
            action, pw, ph, bristle=(self.brush_style == "bristle-brush")
        )

    def evaluate_canvas(self) -> dict[str, float]:
        """Compute honest full-image evaluation metrics (SSIM, per-channel R^2, PSNR, L1, loss)."""
        diff = self.canvas_f32 - self.target_f32
        mse = float(np.mean(diff * diff))
        l1 = float(np.mean(np.abs(diff)))
        psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-10)))
        r2 = float(1.0 - mse / self.target_channel_var)
        ssim = compute_ssim(self.canvas_f32, self.target_f32, win_size=7)
        perceptual_loss = compute_perceptual_loss(self.canvas_f32, self.target_f32)
        return {
            "ssim": ssim,
            "r2": r2,
            "psnr": psnr,
            "l1": l1,
            "mse": mse,
            "perceptual_loss": perceptual_loss,
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._init_episode_state()
        self.cur_box = self._select_focus_box()
        obs = self._make_obs(self.cur_box)
        info = {
            "step": self.step_count,
            "max_triangles": self.max_triangles,
            "focus_box": self.cur_box,
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        raw_in = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self.smooth_actions:
            # Smooth tanh mapping keeps exploration samples away from dead clip walls
            a = np.tanh(2.5 * raw_in).astype(np.float32)
            tail_excess = np.maximum(0.0, np.abs(raw_in) - 0.70)
            bound_penalty = float(2.0 * np.mean(tail_excess * tail_excess))
        else:
            a = raw_in
            bound_penalty = 0.0
        x0, y0, x1, y1 = self.cur_box
        pw, ph = x1 - x0, y1 - y0

        alpha_f = self.alpha_min + (self.ALPHA_MAX - self.alpha_min) * (
            0.5 * (float(a[10]) + 1.0)
        )

        prev_patch_f32 = self.canvas_f32[y0:y1, x0:x1]
        targ_patch_f32 = self.target_f32[y0:y1, x0:x1]

        # Rasterize triangle or curved Bézier brushstroke into soft [0, 1] coverage mask
        mask_f = self._rasterize_stroke_mask(a, pw, ph)
        eff_alpha = mask_f * alpha_f
        nonzero = eff_alpha > 0.0

        if self.color_mode == "residual" and np.any(nonzero):
            c_pix = prev_patch_f32[nonzero]
            t_pix = targ_patch_f32[nonzero]
            w_pix = eff_alpha[nonzero, None]
            opt_col = np.clip(
                (t_pix - (1.0 - w_pix) * c_pix) / np.maximum(w_pix, 0.05), 0.0, 1.0
            ).mean(axis=0)
            col_f32 = np.clip(opt_col + 0.25 * a[7:10], 0.0, 1.0)
        else:
            col_f32 = 0.5 * (a[7:10] + 1.0)

        # Alpha-composite stroke onto the opaque canvas patch
        new_patch_f32 = prev_patch_f32.copy()
        if np.any(nonzero):
            w = eff_alpha[nonzero, None]
            new_patch_f32[nonzero] = (1.0 - w) * prev_patch_f32[nonzero] + w * col_f32

        if self.stroke_bbox_reward:
            if np.any(nonzero):
                ys_nz, xs_nz = np.nonzero(nonzero)
                bx0 = max(0, int(xs_nz.min()) - 1)
                by0 = max(0, int(ys_nz.min()) - 1)
                bx1 = min(pw, int(xs_nz.max()) + 2)
                by1 = min(ph, int(ys_nz.max()) + 2)
                min_w = min(3, pw)
                min_h = min(3, ph)
                if (bx1 - bx0) < min_w:
                    cx_i = (bx0 + bx1) // 2
                    bx0 = max(0, min(pw - min_w, cx_i - 1))
                    bx1 = min(pw, bx0 + min_w)
                if (by1 - by0) < min_h:
                    cy_i = (by0 + by1) // 2
                    by0 = max(0, min(ph - min_h, cy_i - 1))
                    by1 = min(ph, by0 + min_h)
                prev_loss, curr_loss = compute_patch_loss_pair(
                    prev_patch_f32[by0:by1, bx0:bx1],
                    new_patch_f32[by0:by1, bx0:bx1],
                    targ_patch_f32[by0:by1, bx0:bx1],
                )
            else:
                prev_loss, curr_loss = 0.0, 0.0
        else:
            prev_loss, curr_loss = compute_patch_loss_pair(
                prev_patch_f32, new_patch_f32, targ_patch_f32
            )
        raw_reward = float((prev_loss - curr_loss) * 100.0)
        if self.reward_area_power > 0.0 and not self.stroke_bbox_reward:
            # Match the exact evaluated grid (2x subsampled for >64px patches) so tiny strokes have zero aliasing bias
            eval_nz = nonzero[::2, ::2] if (pw > 64 or ph > 64) else nonzero
            painted_frac = float(np.mean(eval_nz))
            if painted_frac > 0.0:
                raw_reward = raw_reward / (painted_frac ** self.reward_area_power)
            else:
                raw_reward = 0.0
        reward = (
            float(math.asinh(raw_reward)) if self.reward_squash else raw_reward
        ) - bound_penalty

        # Commit rendered patch to full canvas and update local attention error map
        new_patch_u8 = np.clip(np.rint(new_patch_f32 * 255.0), 0, 255).astype(np.uint8)
        self.canvas_rgb[y0:y1, x0:x1] = new_patch_u8
        self.canvas_f32[y0:y1, x0:x1] = new_patch_f32
        self._update_err_region(x0, y0, x1, y1)

        self.step_count += 1
        terminated = bool(self.step_count >= self.max_triangles)
        truncated = False

        if not terminated:
            self.cur_box = self._select_focus_box()
        obs = self._make_obs(self.cur_box)

        info: dict[str, Any] = {
            "step": self.step_count,
            "max_triangles": self.max_triangles,
            "patch_loss_delta": float(prev_loss - curr_loss),
        }
        if terminated:
            info.update(self.evaluate_canvas())
        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "rgb_array":
            return self.canvas_rgb.copy()
        return None
