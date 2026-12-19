"""Zero-shot inference script: paint any target image with a saved RL painter model without retraining."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from stable_baselines3 import PPO, SAC

from env import TrianglePainterEnv
from train import build_snapshot_steps, compose_comparison_frame

BASE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Paint any target image zero-shot using a saved PPO painter checkpoint "
            "and export a progressive stroke-by-stroke GIF and final PNGs."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(BASE_DIR / "outputs" / "exp6_8k_brush" / "best_model.zip"),
        help="Path to a trained SB3 PPO or SAC .zip model checkpoint.",
    )
    parser.add_argument(
        "--algo",
        type=str,
        choices=["auto", "ppo", "sac"],
        default="auto",
        help="Algorithm type for loading checkpoint ('auto' tries PPO then SAC).",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=str(BASE_DIR / "assets" / "starry-night.jpg"),
        help="Path to any target image to paint.",
    )
    parser.add_argument(
        "--strokes",
        "--triangles",
        dest="strokes",
        type=int,
        default=16_000,
        help="Number of brushstrokes to paint (default: 16000).",
    )
    parser.add_argument(
        "--canvas-size",
        type=int,
        default=256,
        help="Square canvas resolution in pixels, divisible by 4 (default: 256).",
    )
    parser.add_argument(
        "--min-brush-radius",
        type=float,
        default=2.5,
        help="Minimum focus half-size in pixels for fine late-stage details (default: 2.5).",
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
        help="Minimum native-pixel crop width for the Painter Brain's eye (0 = legacy stretch, 36 = native 1:1 context).",
    )
    parser.add_argument(
        "--sharp-upscale",
        action="store_true",
        help="Use NEAREST resampling when upscaling small patches (< obs_size) instead of BILINEAR.",
    )
    parser.add_argument(
        "--factor36-boxes",
        action="store_true",
        help="Snap spotlight box sizes to exact integer factors/multiples of obs_size (match models trained with --factor36-boxes).",
    )
    parser.add_argument(
        "--alpha-min",
        type=float,
        default=0.18,
        help="Minimum brush opacity floor matching the trained model (default: 0.18).",
    )
    parser.add_argument(
        "--residual-gain",
        type=float,
        default=0.75,
        help="Multiplier for Signed Difference channels 6-8 matching the trained model (default: 0.75).",
    )
    parser.add_argument(
        "--smooth-actions",
        action="store_true",
        help="Use smooth tanh(2.5*raw) action mapping (match models trained with --smooth-actions).",
    )
    parser.add_argument(
        "--brush-style",
        type=str,
        choices=["triangle", "smooth-brush", "bristle-brush"],
        default="bristle-brush",
        help="Stroke primitive matching the trained model (default: bristle-brush).",
    )
    parser.add_argument(
        "--background",
        type=str,
        choices=["white", "average"],
        default="white",
        help="Initial canvas background color (default: white).",
    )
    parser.add_argument(
        "--color-mode",
        type=str,
        choices=["learned", "residual"],
        default="learned",
        help="Color mode matching the trained model (default: learned).",
    )
    parser.add_argument(
        "--replay-frames",
        type=int,
        default=120,
        help="Number of frames in painting_steps.gif (default: 120).",
    )
    parser.add_argument(
        "--upscale-size",
        type=int,
        default=256,
        help="Display panel size per side in output GIF/comparison PNG (default: 256).",
    )
    parser.add_argument(
        "--resample",
        type=str,
        choices=["nearest", "bilinear"],
        default="nearest",
        help="Resampling filter when upscaling frames (default: nearest).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(BASE_DIR / "outputs" / "paint"),
        help="Directory for generated GIF and PNGs (default: outputs/paint).",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample stochastic actions instead of deterministic policy mean.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Environment reset seed (default: 0).",
    )
    return parser.parse_args()


def paint_image(args: argparse.Namespace) -> dict[str, float]:
    model_path = Path(args.model)
    image_path = Path(args.image)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"Target image not found: {image_path}")

    resample = (
        Image.Resampling.NEAREST
        if args.resample == "nearest"
        else Image.Resampling.BILINEAR
    )

    print(f"Loading model : {model_path}", flush=True)
    if args.algo == "sac":
        model = SAC.load(str(model_path), device="auto")
    elif args.algo == "ppo":
        model = PPO.load(str(model_path), device="auto")
    else:
        try:
            model = SAC.load(str(model_path), device="auto")
        except Exception:
            model = PPO.load(str(model_path), device="auto")

    # Infer obs_size and channel count (9 legacy vs 10 scale-aware) from loaded policy
    obs_shape = model.observation_space.shape
    if obs_shape[0] in (9, 10):
        obs_channels, obs_size = int(obs_shape[0]), int(obs_shape[1])
    else:
        obs_size, obs_channels = int(obs_shape[0]), int(obs_shape[2])

    env = TrianglePainterEnv(
        target_image_path=image_path,
        canvas_size=args.canvas_size,
        obs_size=obs_size,
        max_triangles=args.strokes,
        min_brush_radius=args.min_brush_radius,
        brush_style=args.brush_style,
        include_scale_channel=(obs_channels >= 10),
        visit_penalty=args.visit_penalty,
        fine_pad=args.fine_pad,
        min_obs_crop=args.min_obs_crop,
        sharp_upscale=args.sharp_upscale,
        factor36_boxes=args.factor36_boxes,
        alpha_min=args.alpha_min,
        residual_gain=args.residual_gain,
        smooth_actions=args.smooth_actions,
        background=args.background,
        color_mode=args.color_mode,
        eval_mode=True,
    )

    is_brush = args.brush_style != "triangle"
    unit_title = "Stroke" if is_brush else "Triangle"
    style_label = (
        "Bristle Brush"
        if args.brush_style == "bristle-brush"
        else ("Curved Brush" if is_brush else "Triangles")
    )

    snapshot_steps = build_snapshot_steps(
        args.strokes, max_frames=max(10, args.replay_frames)
    )
    log_interval = max(1, args.strokes // 10)

    t0 = time.time()
    obs, _ = env.reset(seed=args.seed)

    # Frame 0: clean untouched canvas before the first brushstroke lands
    m0 = env.evaluate_canvas()
    replay_frames: list[np.ndarray] = [
        compose_comparison_frame(
            canvas_rgb=env.canvas_rgb,
            target_rgb=env.target_rgb,
            header_text=(
                f"{unit_title} 0/{args.strokes:,} | "
                f"SSIM: {m0['ssim'] * 100.0:.1f}% | PSNR: {m0['psnr']:.1f} dB"
            ),
            left_label=f"{unit_title} 0 / {args.strokes:,}",
            right_label="Target Image",
            upscale_size=args.upscale_size,
            resample=resample,
        )
    ]

    terminated = False
    truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=not args.stochastic)
        obs, _, terminated, truncated, info = env.step(action)
        step_idx = int(info["step"])

        if step_idx in snapshot_steps:
            snap_m = info if terminated else env.evaluate_canvas()
            replay_frames.append(
                compose_comparison_frame(
                    canvas_rgb=env.canvas_rgb,
                    target_rgb=env.target_rgb,
                    header_text=(
                        f"{unit_title} {step_idx:,}/{args.strokes:,} | "
                        f"SSIM: {snap_m['ssim'] * 100.0:.1f}% | "
                        f"PSNR: {snap_m['psnr']:.1f} dB"
                    ),
                    left_label=f"{unit_title} {step_idx:,} / {args.strokes:,}",
                    right_label="Target Image",
                    upscale_size=args.upscale_size,
                    resample=resample,
                )
            )

        if step_idx % log_interval == 0 or terminated:
            cur_m = info if terminated else env.evaluate_canvas()
            elapsed = time.time() - t0
            print(
                f"[{unit_title} {step_idx:>6,}/{args.strokes:,}] "
                f"({elapsed:5.1f}s) | "
                f"SSIM: {cur_m['ssim'] * 100.0:5.1f}% | "
                f"R2: {cur_m['r2'] * 100.0:5.1f}% | "
                f"PSNR: {cur_m['psnr']:5.2f} dB | "
                f"Loss: {cur_m['perceptual_loss']:.4f}",
                flush=True,
            )

    final_metrics = env.evaluate_canvas()
    elapsed = time.time() - t0

    # Export progressive drawing GIF
    steps_gif_path = output_dir / "painting_steps.gif"
    step_ms = max(65, min(140, int(10_000 / len(replay_frames))))
    durations = [step_ms] * len(replay_frames)
    durations[0] = 450
    durations[-1] = 2400
    imageio.mimsave(steps_gif_path, replay_frames, duration=durations, loop=0)

    # Export side-by-side comparison PNG and standalone painting PNG
    comp_frame = compose_comparison_frame(
        canvas_rgb=env.canvas_rgb,
        target_rgb=env.target_rgb,
        header_text=(
            f"Zero-Shot ({args.strokes:,} strokes) | "
            f"SSIM: {final_metrics['ssim'] * 100.0:.1f}% | "
            f"R2: {final_metrics['r2'] * 100.0:.1f}% | "
            f"PSNR: {final_metrics['psnr']:.1f} dB"
        ),
        left_label=f"{style_label} ({args.strokes:,})",
        right_label=image_path.name,
        upscale_size=args.upscale_size,
        resample=resample,
    )
    comp_png_path = output_dir / "painting_comparison.png"
    final_png_path = output_dir / "painting_final.png"
    Image.fromarray(comp_frame, mode="RGB").save(comp_png_path)
    Image.fromarray(env.canvas_rgb, mode="RGB").save(final_png_path)

    print(f"\n=== Painted in {elapsed:.1f}s (no retraining!) ===", flush=True)
    print(f"Saved replay GIF    : {steps_gif_path}", flush=True)
    print(f"Saved comparison PNG: {comp_png_path}", flush=True)
    print(f"Saved standalone PNG: {final_png_path}", flush=True)

    env.close()
    return final_metrics


def main(args: Optional[argparse.Namespace] = None) -> None:
    if args is None:
        args = parse_args()
    paint_image(args)


if __name__ == "__main__":
    main()
