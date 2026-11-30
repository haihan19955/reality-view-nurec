# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased] - v0.3

ReconDrive condition and fully generated output.

### Added
- One ReconDrive pass per frame (`realityview/ffgs.py`, `realityview/condition.py`): multi-view camera tokens,
  depth for vehicle proxies and keyframe Gaussians; `prepare_gs.py` builds the training cache.
- Camera features `dino+rd` (zero-initialized second projection) and `--geo_src gs` in training.
- Tracked objects (`realityview/tracks.py`): moving cars carried to the current time, textured vehicle proxies.
- `scripts/demo/freeview_demo.py`: scripted free-view rollout of a held-out scene.

### Changed
- The geometry condition is the Gaussian render of the target view; nothing is pasted, every pixel is generated.
- Live viewer in gs mode: vehicle proxies precomputed at start-up (11–17 fps), Gaussian render seeds the context
  after a view jump.
- Trained on 56 scenes (was 12), 10000 steps.

## [0.2.0] - 2026-11-27

Video student with free viewpoint and a real-time drag viewer.

### Added
- NuRec teacher pipeline for video: chase-camera sequences (`render_teacher.py`), random smooth orbit tracks
  (`render_orbit.py`) and Difix-ref clean-up with per-view reference cameras and fp16 (`clean_teacher.py`).
- Video student (`realityview/student.py`): Wan2.1-1.3B + LoRA, 8 frames per chunk, conditioned on the previous
  frame, DINOv2 camera tokens, ego motion and, with `--free_view`, the target camera pose.
- Pixel-aligned point-cloud conditioning (`realityview/warp.py`, `prepare_warp.py`): DA3 depth scaled to lidar,
  accumulated over 2 s and splatted into the target camera.
- Training (`scripts/student/train.py`) with context corruption, observed-pixel loss weighting, A/B helpers
  (`--stop_at`, `--start_step`) and per-camera-kind validation; MeanFlow distillation to 1 step (`distill.py`).
- Optional DINOv3 features (`prepare.py --dino3`, `--feat dino3`).
- Real-time viewer (`viewer/live.py`, `live.html`): TAEHV decoding, mouse-drag orbit, instant reprojection preview
  while dragging.
- Benchmarks: NuRec extrapolation quality, video student rollouts.
- Bilingual README, reproduction guide, contributing guide, CI (ruff, compile, shell syntax).

### Changed
- Point-cloud splatting runs in one pass over all layers: 3.5× faster with identical output.

## [0.1.0] - 2026-11-24

Frame model: DA3 metric depth + one-step MeanFlow inpainting on NuRec scenes, interactive viewer, depth benchmark.

[0.2.0]: https://github.com/haihan19955/reality-view-nurec/compare/dc7adf0...v0.2.0
[0.1.0]: https://github.com/haihan19955/reality-view-nurec/commit/dc7adf0
