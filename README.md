# Starry Night RL Painter

A local-first Python Reinforcement Learning project that trains an AI painter from scratch on a **standard laptop CPU** to recreate Vincent van Gogh's *The Starry Night* using real anti-aliased curved oil brushstrokes—evolving from **model-free Proximal Policy Optimization (PPO)** to **Model-Based Actor-Critic RL** with a frozen differentiable neural brushstroke renderer (inspired by [*Learning to Paint*](https://arxiv.org/abs/1903.04411), Huang et al., ICCV 2019).

When trained **strictly on unmodified crops of *The Starry Night*** (no color augmentation, flips, or synthetic data), the painter learns *Starry Night*'s exact color palette and curved impasto brushwork—and automatically carries that style over **zero-shot** when handed completely unseen masterpieces like Van Gogh's *Self-Portrait*, Da Vinci's *Mona Lisa*, Dalí's *The Persistence of Memory*, and Michelangelo's *The Creation of Adam*.

<p align="center">
  <img src="media/starry_night_ppo_vs_exp_a.gif" alt="Starry Night: Original vs Best PPO (96,000 strokes) vs Model-Based Actor-Critic RL (14,980 strokes)" width="100%"/>
</p>

---

## Zero-Shot *Starry Night* Style Transfer (No Retraining)

Trained **solely on raw *The Starry Night*** (`checkpoints/painter_brain_starry_only.pt`) and evaluated zero-shot from a blank white canvas on paintings it has never seen (~20–30 seconds each on CPU):

| Van Gogh — *Self-Portrait* (`16,712` strokes) | Leonardo da Vinci — *Mona Lisa* (`13,643` strokes) |
| :---: | :---: |
| <img src="media/van_gogh_starry_style.gif" alt="Van Gogh Self-Portrait painted in Starry Night style" width="440"/> | <img src="media/mona_lisa_starry_style.gif" alt="Mona Lisa painted in Starry Night style" width="440"/> |
| **Salvador Dalí — *The Persistence of Memory* (`13,674` strokes)** | **Michelangelo — *The Creation of Adam* (`12,664` strokes)** |
| <img src="media/dali_starry_style.gif" alt="Dali Persistence of Memory painted in Starry Night style" width="440"/> | <img src="media/creation_of_adam_starry_style.gif" alt="Creation of Adam painted in Starry Night style" width="440"/> |

> **Full-resolution final PNGs** (true 24-bit color) are in [`media/final_4_images/`](media/final_4_images/), and a combined 1080p 2×2 live video is included at [`media/showcase_2x2_grid.mp4`](media/showcase_2x2_grid.mp4).

---

## Results: Model-Free PPO vs. Model-Based Actor-Critic RL

All scores are computed on `256×256` *The Starry Night* starting from a **blank white canvas**, using real anti-aliased Pillow curved tapered brushstrokes (zero palette-assisted color shortcuts—the network predicts all 12 parameters `[x0, y0, x1, y1, x2, y2, r0, r1, R, G, B, alpha]` directly from pixels):

| Approach | Real Curved Strokes | Structural Similarity (`@256px`) | Variance Explained (`R²`, `@256px`) | Peak Signal-to-Noise Ratio | Dark Cypress Correlation | Structural Similarity (`@128px`) |
|---|---:|---:|---:|---:|---:|---:|
| **Pure PPO (`Exp 24`, best model-free)** | `48,000` | `61.2%` | `83.0%` | `24.60 dB` | `0.721` | — |
| **Pure PPO (`Exp 24`, 2× stroke budget)** | `96,000` | `66.0%` | `84.9%` | `25.11 dB` | — | `74.3%` *(at 120k)* |
| **Model-Based RL (Diverse, fast pass)** | **`5,682`** *(8.4× fewer)* | `59.0%` | `80.2%` | `23.91 dB` | `0.774` | `78.8%` |
| **Model-Based RL (Starry-Only / Exp A)** | **`14,980`** *(6.4× fewer)* | **`68.5%`** | **`85.6%`** | **`25.31 dB`** | **`0.813`** | — |
| **Model-Based RL (Diverse Baseline)** | **`14,980`** *(6.4× fewer)* | **`70.7%`** | **`85.7%`** | **`25.33 dB`** | **`0.838`** | **`86.8%`** |

### Head-to-Head Showdown (Including `2.8×` Brightened Dark Cypress Tree Close-Ups)

Pure PPO struggled across 36 experiments to resolve the low-contrast terracotta veins inside the dark cypress tree; Model-Based Actor-Critic RL recovers those veins cleanly in **6.4× fewer strokes**:

<p align="center">
  <img src="media/ultimate_showdown_vs_exp24.png" alt="5-column comparison vs Exp 24 PPO with 2.8x brightened Cypress close-ups" width="100%"/>
</p>

### 1-Variable Controlled A/B Test: Diverse Training vs. Raw *Starry Night* Only (Experiment A)

Removing rotations, flips, color-channel swaps, and synthetic shapes (keeping every other hyperparameter, network weight initialization, and random seed identical) reveals how training distribution alone controls **faithful painting vs. emergent style transfer**:

<p align="center">
  <img src="media/experiment_a_vs_baseline.png" alt="4-painting A/B comparison of Diverse Baseline vs Experiment A (Raw Starry Night Only)" width="100%"/>
</p>

---

## How It Works

### Phase 1 — Frozen Differentiable "Glass Brush" (`neural_renderer.py`)
Pillow's `ImageDraw` renderer is a non-differentiable black box—standard RL (PPO) has to wiggle sliders randomly and guess which stroke knob helped. In Phase 1, we train a lightweight `1.77M`-parameter PyTorch decoder (`GlassBrushNet`, `PixelShuffle` + `SiLU` + `LayerNorm`) on `320,000` random curved tapered quadratic Bézier strokes (`~3.5` min on CPU) until it imitates anti-aliased Pillow strokes with **`MSE = 0.00204` (`L1 = 0.0073`)**, then **permanently freeze its weights**:

<p align="center">
  <img src="media/renderer_verification.png" alt="Phase 1 verification: Real Pillow brushstrokes vs Frozen Glass Brush neural renderer" width="100%"/>
</p>

### Phase 2 — Two-Beat Model-Based Actor-Critic Loop (`glass_painter.py`)
With the frozen Glass Brush acting as a differentiable bridge, exact gradients flow straight from pixel/structural error back into all 12 brushstroke parameters:
- **Painter Brain / Actor (`LocalPeakPainter`, `661k` params):** Uses bounded learned spatial attention (`Straight-Through Top-1` peak selection) to focus on one high-error hotspot `(cx, cy)`, extracts a differentiable `16×16` local brush-tip window (`[Canvas, Target, Diff, 3× Diff, LocalXY]`) scaled to physical `brush_scale`, and predicts one curved tapered stroke.
- **Crystal Ball / Critic (`CrystalBallCritic`, `343k` params):** Predicts discounted future remaining canvas error `E(C_t) ≥ 0` via exact 1-step Bellman targets (`γ = 0.85`).
- **Two-Beat Training Dance (`900` rounds × `10` updates = `9,000` updates, ~19 min on CPU):**
  1. **Beat 1 (Train Critic only):** Updates `CrystalBallCritic` against real Bellman receipts stored in a `12,288`-entry replay buffer (`MemoryNotebook`).
  2. **Beat 2 (Lock Critic + Glass Brush → Train Actor only):** Minimizes `70%` immediate dark-aware perceptual + differentiable Structural Similarity (`SSIM`) loss + `30%` locked Crystal Ball predicted future error, flowing calculus gradients cleanly through both frozen networks into `LocalPeakPainter` alone.
- **Seamless Paint-Time Inference (`paint_zeroshot.py`):** Renders real unclipped Pillow brushstrokes in global canvas coordinates across coarse-to-fine overlapping grids and dark-aware error-guided sliding windows—eliminating tile-grid seams completely.

### Key Engineering Lessons Learned
1. **`GroupNorm` erases flat colors:** Spatial mean-subtraction normalization wiped out absolute RGB hue/brightness on smooth regions (causing inverted colors). Removing spatial normalization restored accurate color prediction immediately.
2. **Naive delta-reward critics cancel 90% of the gradient:** Predicting future *improvements* (`L(C_t) - L(C_T)`) makes a worse canvas look like it has *more* reward left to earn, fighting the immediate loss gradient. Reformulating the critic to predict **discounted future remaining error `E(C_t) ≥ 0`** is mathematically equivalent to the Bellman objective while ensuring both terms pull in the exact same direction (critic correlation locked onto `0.99–1.00`).
3. **Breaking the "fat-blob" zero-gradient trap:** When a wide stroke's color settles onto the local canvas average (`rgb ≈ C`), `∂C_next / ∂geom = α (rgb − C) ∂M / ∂geom ≈ 0`, freezing position and radius. Conditioning the painter on a shrinking physical `brush_scale` (broad wash → fine-liner) with `Top-1` spatial peak targeting broke the trap cleanly.

---

## Quickstart

### 1. Install Dependencies
```bash
git clone https://github.com/ahilltob/starry-night-rl-painter.git
cd starry-night-rl-painter
pip install -r requirements.txt
```

### 2. Paint Any Photo Zero-Shot (~20–30s on CPU, Using Included Checkpoints!)

**In *Starry Night* Style (Experiment A checkpoint — default):**
```bash
python paint_zeroshot.py --image assets/mona-lisa.jpg --output-dir outputs/demo_mona_lisa --name mona_lisa
```

**In Faithful Colors (Diverse Baseline checkpoint):**
```bash
python paint_zeroshot.py \
  --image assets/dali.jpg \
  --checkpoint checkpoints/painter_brain_diverse.pt \
  --output-dir outputs/demo_dali_faithful \
  --name dali
```

### 3. Train From Scratch on CPU

**Phase 1 — Train the Frozen Differentiable Glass Brush (~3.5 min on CPU):**
```bash
python neural_renderer.py --steps 5000
```

**Phase 2 — Train Model-Based Actor-Critic RL Painter (~19 min on CPU):**
```bash
# Experiment A: 100% raw unmodified Starry Night crops (emergent Starry Night style)
python glass_painter.py --rounds 900 --eval-every 75 --starry-only --output-dir outputs/my_starry_only

# Diverse Baseline: Starry Night + rotations/flips/color-shuffles/procedural shapes (universal painter)
python glass_painter.py --rounds 900 --eval-every 75 --output-dir outputs/my_diverse_painter
```

**Legacy Model-Free PPO Baseline (`env.py` / `train.py` / `paint.py`):**
```bash
python paint.py --model checkpoints/ppo_exp24_best.zip --image assets/starry-night.jpg --strokes 48000 --canvas-size 256
```

---

## Interactive Visual Guides (`docs/`)

This project includes 9 standalone interactive HTML visualizers built while exploring the math and mechanics of PPO vs. Model-Based Actor-Critic RL (open any `.html` file directly in your browser):

- [`docs/rl_vs_differentiable_painter.html`](docs/rl_vs_differentiable_painter.html) — Why model-free PPO hits a "brick wall" vs. a differentiable Glass Brush
- [`docs/differentiable_painter_visual_flow.html`](docs/differentiable_painter_visual_flow.html) — Clean animated signal flow through Painter Brain → Glass Brush → Loss
- [`docs/why_the_rl_planner_exists.html`](docs/why_the_rl_planner_exists.html) — Greedy 1-step vs. 50-step vanishing gradients vs. the Crystal Ball Critic
- [`docs/weights_two_step_dance.html`](docs/weights_two_step_dance.html) — Live weight-locking walkthrough of Beat 1 (Critic) vs. Beat 2 (Actor)
- [`docs/complete_7step_walkthrough.html`](docs/complete_7step_walkthrough.html) — Full 7-step chronological training movie
- [`docs/two_move_crystal_ball.html`](docs/two_move_crystal_ball.html) — Interactive 2-move Sky+Moon game demonstrating lookahead planning
- [`docs/experiment_lineage_map.html`](docs/experiment_lineage_map.html) — Full lineage across our pure-PPO experiments (`Exp 0–29`)
- [`docs/model_vision_explorer.html`](docs/model_vision_explorer.html) — Exact `(36×36×9)` pixel-level vision inspector from the PPO experiments
- [`docs/rl_painter_visual_guide.html`](docs/rl_painter_visual_guide.html) — Early visual introduction to the brushstroke environment

---

## Repository Structure

```text
starry-night-rl-painter/
├── neural_renderer.py         # Phase 1: Differentiable Glass Brush neural renderer (64x64 Bézier strokes)
├── glass_painter.py           # Phase 2: Model-Based Actor-Critic RL (LocalPeakPainter + CrystalBallCritic)
├── paint_zeroshot.py          # Reusable zero-shot painter for any photo (preserves natural aspect ratio)
├── env.py                     # Custom Gymnasium environment (model-free PPO / SAC brushstroke & triangle modes)
├── train.py                   # PPO / SAC training harness + custom CNN feature extractors
├── paint.py                   # Zero-shot evaluation script for saved Stable-Baselines3 PPO checkpoints
├── requirements.txt           # Python dependencies
├── assets/                    # Starry Night + zero-shot test paintings (Van Gogh, Mona Lisa, Dalí, Adam, Sunset)
├── checkpoints/               # Included pretrained weights (Glass Brush, Starry-Only, Diverse, PPO Exp 24)
├── media/                     # Animated showcase GIFs, comparison banners, final 24-bit PNGs, 1080p MP4
└── docs/                      # 9 standalone interactive HTML visualizers
```

---

## Reference

- Zhewei Huang, Wen Heng, and Shuchang Zhou, *"Learning to Paint With Model-based Deep Reinforcement Learning"*, **ICCV 2019** ([arXiv:1903.04411](https://arxiv.org/abs/1903.04411)).

## License

MIT License — see [`LICENSE`](LICENSE).
