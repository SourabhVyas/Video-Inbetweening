# Animation Inbetweening with Latent Rectified-Flow Transformers

Predicting the **middle frame** of a hand-drawn animation from its two neighbouring keyframes, comparing a pixel-space UNet against latent diffusion transformers (DiTs) trained with rectified flow on [ATD-12k](https://github.com/lisiyao21/AnimeInterp).


![Qualitative comparison](media/qualitative.png)
*Rows: small, medium and large motion. Columns: ground truth, Average, UNet, DiT-concat, DiT-xattn.*

---

## Why this is hard

Hand-drawn animation is usually drawn "on twos" or "threes", so neighbouring drawings can be tens of pixels apart. Frames have large flat colour regions, thin sharp lines, no motion blur and exaggerated, uneven motion. These properties break the assumptions behind many flow-based interpolators.

We study the simplest version of the problem: given `f1` and `f3`, predict `f2`, and ask:

1. Does a latent rectified-flow transformer beat a pixel-space regression network?
2. Does cross-attention to the keyframes help beyond channel concatenation?
3. How do the answers change with the amount of motion and the number of sampling steps?

## Models compared

| Model | Where it runs | How it sees the keyframes | Params |
|---|---|---|---|
| **Average** | pixel space | `(f1 + f3) / 2`, no training | – |
| **UNet** | pixel space | 6-channel input, trained with Charbonnier + 0.1 · VGG loss | 50.6M |
| **DiT-concat** | latent space (frozen `sd-vae-ft-mse`) | keyframe latents concatenated channel-wise (12 ch) | 129.6M |
| **DiT-xattn** | latent space (frozen `sd-vae-ft-mse`) | same concat input **plus** cross-attention to keyframe tokens in every block | 193.4M |

Both DiTs share data, VAE, optimiser and schedule, so the way keyframes are used is the only difference between them. They use adaLN-Zero time conditioning, 2D sine-cosine position embeddings, and are trained with the rectified-flow velocity objective. Sampling uses Euler steps.

All three trained models use 100k steps on a single NVIDIA A40.

## Results

Evaluated on the 2,000-triplet ATD-12k test split at 960 × 540 (DiTs use 4 Euler steps, EMA weights).

| Model | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | Edge F1 ↑ | Edge Chamfer ↓ |
|---|---|---|---|---|---|---|
| Average | 24.82 | 0.870 | 0.162 | 0.100 | 0.620 | 3.63 |
| UNet | **28.51** | **0.928** | **0.131** | 0.120 | 0.706 | 3.44 |
| DiT-concat | 27.28 | 0.893 | 0.143 | 0.088 | 0.755 | 2.53 |
| DiT-xattn | 27.42 | 0.895 | 0.139 | **0.084** | **0.760** | **2.45** |

**Key findings**

- **A perception vs. distortion trade-off.** The UNet wins on pixel-matching metrics (PSNR, SSIM, LPIPS) but produces soft output. The DiTs draw lines much closer to the true ones (edge F1 0.760 vs 0.706; Chamfer 2.45 vs 3.44 px), which is what matters for line art.
- **Cross-attention helps on every standard metric** over channel concatenation (paired bootstrap, all 95% CIs exclude zero), at the cost of ~49% more parameters.
- **The gain grows with motion.** DiT-xattn's PSNR gain over DiT-concat is +0.09 / +0.11 / +0.25 dB for small / medium / large motion, and its edge lead over the UNet widens as motion increases (large motion: edge F1 0.705 vs 0.616).
- **Sampling steps trade pixel accuracy for sharpness.** Fewer steps give higher PSNR; 8–16 steps give the sharpest lines. We use 4 steps, which gives the best LPIPS.

See the report for the motion-group breakdown, the sampling-step ablation, and a discussion of the midpoint metrics (and why we don't use symmetry error to rank models).

## Video demo



The same clip, side by side. **Base** is the original at 4 fps; the other three are interpolated up to 16 fps.
 
<table>
<tr>
<td align="center">
<b>Base</b> (4 fps)<br>
<video src="https://github.com/SourabhVyas/Video-Inbetweening/raw/main/media/hold.mp4" controls muted loop width="100%"></video>
</td>
<td align="center">
<b>Average</b> (16 fps)<br>
<video src="https://github.com/SourabhVyas/Video-Inbetweening/main/media/average.mp4" controls muted loop width="100%"></video>
</td>
</tr>
<tr>
<td align="center">
<b>UNet</b> (16 fps)<br>
<video src="https://github.com/SourabhVyas/Video-Inbetweening/raw/main/media/unet.mp4" controls muted loop width="100%"></video>
</td>
<td align="center">
<b>DiT-xattn</b> (16 fps)<br>
<video src="https://github.com/SourabhVyas/Video-Inbetweening/raw/main/media/dit_xattn.mp4" controls muted loop width="100%"></video>
</td>
</tr>
</table>
 
If a player doesn't load, open the files directly: [Base](media/hold.mp4) · [Average](media/average.mp4) · [UNet](media/unet.mp4) · [DiT-xattn](media/dit_xattn.mp4)
 

Things to look for: Average ghosts both keyframes on top of each other, the UNet is smooth but smears fine detail, and DiT-xattn keeps crisp lines through the motion.

## Repository layout

```
.
├── configs/             # unet.yaml, dit_concat.yaml, dit_xattn.yaml
├── src/
│   ├── models/          # unet.py, dit.py (DiT-concat), dit_xattn.py
│   ├── data/            # dataset.py, cache_latents.py (VAE latent cache)
│   ├── demo/            # video interpolation demo
│   ├── train.py         # training (UNet and DiTs, resumable)
│   ├── infer.py         # predict f2 for a test split
│   ├── metrics.py       # PSNR, SSIM, LPIPS, DISTS, etc.
│   ├── verify_preds.py  # sanity-check prediction folders
│   ├── flow.py          # rectified flow: interpolation + Euler sampler
│   ├── vae.py, losses.py, utils.py, interp.py, download_weights.py
├── media/               # images and videos used in this README
└── data/                # (not included) put ATD-12k here
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate

# Install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install torch torchvision
pip install diffusers transformers accelerate lpips piq opencv-python numpy pandas pyyaml pillow

# Pre-download the VAE, VGG16 (UNet loss) and LPIPS/DISTS weights
python -m src.download_weights
```

### Data

Download **ATD-12k** from the [AnimeInterp repository](https://github.com/lisiyao21/AnimeInterp) and arrange it so each triplet is a folder containing `frame1`, `frame2`, `frame3` (`.png` or `.jpg`):

```
data/
├── train_10k/
│   ├── <triplet_name>/frame1.png  frame2.png  frame3.png
│   └── ...
└── test_2k_540p/
    └── <triplet_name>/frame1.png  frame2.png  frame3.png
```

All training frames are resized to the test resolution (960 × 540) so that training and testing match.

## Usage

All commands are run from the repo root as modules (`python -m src.<name>`).

### 1. Cache VAE latents (DiTs only)

Encodes every training triplet (and its horizontal flip) once, so DiT training doesn't re-run the VAE.

```bash
python -m src.data.cache_latents --config configs/dit_concat.yaml
```

### 2. Train

```bash
python -m src.train --config configs/unet.yaml
python -m src.train --config configs/dit_concat.yaml
python -m src.train --config configs/dit_xattn.yaml
```

Checkpoints and logs go to `runs/<name>/` (`latest.pt`, `final_ema.pt`, `log.csv`). Training resumes automatically from `latest.pt`; pass `--fresh` to start over.

### 3. Predict the middle frames

```bash
python -m src.infer --model average
python -m src.infer --model unet
python -m src.infer --model dit_concat --steps 4
python -m src.infer --model dit_xattn  --steps 4
```

Predictions are written as PNGs to `outputs/preds/test_2k_540p/<model>/`. Note that `--steps` defaults to 25, so pass `--steps 4` to reproduce the reported numbers.

```bash
python -m src.verify_preds --expect 2000   # check file counts and image sizes
```

### 4. Evaluate

```bash
python -m src.metrics --add-gt
```

Writes `summary.csv`, `by_motion.csv` and paired-bootstrap comparisons to `eval_results/test_2k_540p/`.

### 5. Interpolate your own video

Put clips (video files, or folders of frames) in `demo_clips/`, then:

```bash
python -m src.demo.run_demo \
    --clips ./demo_clips \
    --models hold average unet dit_xattn \
    --src-fps 4 --out-fps 16 --steps 4
```

The demo detects duplicate frames and shot cuts, then fills each gap by recursively predicting midpoints. It writes one video per model plus a labelled `compare.mp4` to `outputs/demo/<clip>/`. Use `--analyze-only` to inspect shot detection without running any model.

## Limitations

- We predict only the single midpoint frame; longer gaps are handled by recursive midpoint prediction in the demo.
- ATD-12k's ground-truth middle frame is not guaranteed to be exactly halfway in time, so the midpoint metrics should be read as a measure of how well-centred a prediction is, not how correct it is.
- Models were trained once (one seed, 100k steps), and the sampling-step ablation uses the first 300 test triplets only.

## Acknowledgements

- Dataset: [ATD-12k](https://github.com/lisiyao21/AnimeInterp) (Siyao et al., CVPR 2021)
- Architecture and objective: DiT (Peebles & Xie, 2023), rectified flow (Liu et al., 2023), latent diffusion / `sd-vae-ft-mse` (Rombach et al., 2022)