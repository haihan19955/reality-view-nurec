# Video student (v0.2): reproduction guide

This guide trains the free-view video student from scratch and runs the live viewer. The numbers below were measured
on one RTX 4090 (24 GB) with 12 NuRec scenes: 10 for training, 2 held out (`e8cf41e8`, `ff28f961`).

## 1. Models and third-party code

Everything goes under `$RV_MODELS` (default `~/models`):

| Folder | Source | Used by |
|---|---|---|
| `wan2.1-1.3b/` | [Wan-AI/Wan2.1-T2V-1.3B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) | student backbone + VAE |
| `DA3METRIC-LARGE/` | `bash scripts/setup/install_da3.sh` | metric depth for the point cloud |
| `taehv/` (`taehv.py`, `taew2_1.pth`) | [madebyollin/taehv](https://github.com/madebyollin/taehv) | fast VAE in the live viewer |
| `difix_ref/` | [nvidia/difix_ref](https://huggingface.co/nvidia/difix_ref) (non-commercial) | teacher clean-up |
| `dinov2/` + `dinov2_vitl14_pretrain.pth` | optional, otherwise downloaded through `torch.hub` | camera features |
| `dinov3-vitl16/` | optional, gated: [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | `--feat dino3` |

Difix needs an older diffusers stack, so it is loaded from its own folder. See the docstring of
`scripts/nurec/clean_teacher.py` (`RV_THIRD_PARTY`, `DIFIX_DEPS`, `DIFIX_CODE`).

## 2. Teacher data

NuRec scenes (`.usdz`) go into `$NUREC_SCENES`, and the gRPC stubs are generated with `scripts/nurec/setup_client.sh`.
The renderer is a Docker container (`carlasimulator/nvidia-nurec-grpc:0.2.0`) that can load one scene at a time;
the `render_all_*` scripts start one container per scene.

| Step | Command | Output | Time (12 scenes) |
|---|---|---|---|
| Chase views + 6 rig inputs + lidar depth | `bash scripts/nurec/render_all_teacher.sh` | `$RV_WORK/teacher/<scene>/` | not timed |
| 6 orbit tracks per scene | `bash scripts/nurec/render_all_orbit.sh` | `orbit<i>/`, `meta.json` updated | ~12 min |
| Difix clean-up | `python scripts/nurec/clean_teacher.py --fp16` | `<k>_fix.jpg` | ~2 h |

To grow the dataset: `python scripts/nurec/make_download_list.py N` picks N scenes that have the rear cameras the
input rig needs (about a third of NuRec scenes do not), checked remotely from each `.usdz` directory without
downloading it. `bash scripts/nurec/process_new_scenes.sh` then runs every step below for new scenes, and
`scripts/nurec/watch_downloads.sh` does that automatically as browser downloads finish.

Orbit tracks (`render_orbit.py`) are random but smooth (keyframes every 1.5 s, smoothstep) and seeded per scene.
Their range is limited to what NuRec renders cleanly: pitch 8–35°, distance 6–12 m, camera at most 5 m high. Higher
views smear, and cameras inside trees happen. Check `work/outputs/` contact sheets before training.

## 3. Training cache

| Step | Command | Writes to `$RV_WORK/student_cache/<scene>/` | Time |
|---|---|---|---|
| Latents, features, ego motion, camera poses | `python scripts/student/prepare.py [--dino3]` | `lat/c*.pt`, `dino.npy`, `ego.npy`, `cams.npy`, `index.json` | ~25 min |
| Point-cloud warps | `python scripts/student/prepare_warp.py` | `lat/w*.pt`, `lat/m*.pt`, `warp_done` | ~35 min |

The warp fills what the current frame does not see with points of the past 2 s. Past points inside a tracked
object's cuboid (NuRec `sequence_tracks.json`, kept in `teacher/<scene>/nurec/`) are moved with the object to the
current time (`realityview/tracks.py`), so passing cars do not leave smeared trails, and splat gaps up to ~6 px are
closed (dark streaks on the road near the camera). For scenes whose `.usdz` is gone,
`python scripts/nurec/fetch_annotations.py` reads the annotation files straight from the dataset (~6 MB per scene);
`prepare_warp.py --force` re-renders the existing warps.

Both are incremental: new cameras (for example new orbit tracks) are added without redoing the rest. Chunks are 9
frames (1 context + 8 new), every 2 frames on chase cameras and every 4 frames on orbit tracks: 4617 training chunks.
Disk: teacher ~9 GB, cache ~10 GB.

## 4. Training

```bash
# v1: chase-only student without geometry
python scripts/student/train.py --out $RV_WORK/checkpoints/student
# chase-only student with point-cloud conditioning (geo v3), from v1
python scripts/student/train.py --geo --init $RV_WORK/checkpoints/student/last.pt \
    --p_corrupt 0.5 --obs_w 2 --p_drop_geo 0.1 --out $RV_WORK/checkpoints/student_geo3

# free view: chase + orbit chunks, camera pose in the ego tokens (~4.3 s/step, 6000 steps ≈ 7 h)
python scripts/student/train.py --geo --free_view --init $RV_WORK/checkpoints/student_geo3/last.pt \
    --p_corrupt 0.5 --obs_w 2 --p_drop_geo 0.1 --steps 6000 --out $RV_WORK/checkpoints/student_free
```

- `--free_view` widens the ego-token input layer from 34 to 50. With `--init` from a chase-only checkpoint, the 32
  motion columns are copied and the camera columns start at zero.
- Validation is reported per camera kind and noise level (`VAL step N chase0.2:… orbit0.8:…`) in `log.txt`.
- `--stop_at N` saves and stops early on the full learning-rate schedule (for A/B runs); `--start_step N` continues
  such a run from its `last.pt`.
- Always run `--smoke` first after code changes: it trains 3 steps, validates once and saves.

## 5. Distillation

```bash
python scripts/student/distill.py --teacher $RV_WORK/checkpoints/student_free/last.pt --steps 2500 \
    --out $RV_WORK/checkpoints/student_mf_free         # ~7 s/step, ≈ 5 h
```

The teacher checkpoint decides free view vs chase-only and the feature type (`feat.txt` next to it). Validation
reports the x0 error of 1-step / 2-step sampling against the 8-step teacher. The free-view run reached 0.0149 / 0.0067.

## 6. Evaluation and viewer

```bash
python scripts/student/sample.py --ckpt $RV_WORK/checkpoints/student_mf_free/last.pt --geo --meanflow --steps 1 \
    --scene e8cf41e8 --chase 0                         # rollout video vs teacher, PSNR per chunk
python benchmarks/student/evaluate.py ...              # chase-view metrics table (see its docstring)
bash viewer/run_live.sh [--scene e8cf41e8] [--ckpt …]  # http://localhost:8771
```

Viewer controls: drag = orbit / tilt, wheel = distance, double-click = back to chase, presets below the video.
The status line shows the generation speed and the per-chunk timing (warp / encode / generate / decode).

When measuring latency, keep the page visible: a hidden tab throttles `requestAnimationFrame` and makes the viewer
look several times slower than it is.

## 7. v0.3: ReconDrive condition, no paste

v0.3 replaces the point-cloud warp and the pasted observed pixels with one shared encoder pass per frame (in the
spirit of a shared vision encoder feeding the generator):

- **ReconDrive** (`realityview/ffgs.py`, `realityview/condition.py`) runs once per frame on the 6 rig cameras and
  gives the multi-view tokens (global-attention half of the last aggregator layer, pooled to 8×14 per camera), the
  depth used for the vehicle proxies (replaces DA3), and on keyframes the static Gaussians.
- **Geometry condition**: the Gaussians of the last 4 keyframes (moving objects removed) plus textured vehicle
  proxies, rendered into the target camera. Holes stay empty and every output pixel is generated (no paste).
- **Camera features `dino+rd`**: DINOv2 through the existing projection plus the ReconDrive tokens through a
  zero-initialized second projection, so training starts exactly from the v0.2 model. Replacing DINOv2 outright
  made the loss jump from 0.10 to 1.28.

```bash
python scripts/student/prepare_gs.py [--preview DIR]  # rd.npy, lat/g*.pt, lat/n*.pt, gs_done (~1.5 min/scene)
python scripts/student/train.py --geo --free_view --geo_src gs --feat dino+rd \
    --init $RV_WORK/checkpoints/student_free2/last.pt --p_corrupt 0.5 --p_drop_geo 0.1 \
    --steps 10000 --out $RV_WORK/checkpoints/student_v3            # ~4.1 s/step, ≈ 11.5 h
python scripts/student/distill.py --teacher $RV_WORK/checkpoints/student_v3/last.pt --steps 2500 \
    --out $RV_WORK/checkpoints/student_mf_v3                       # ~6.4 s/step, ≈ 4.5 h
python scripts/demo/freeview_demo.py --ckpt $RV_WORK/checkpoints/student_v3/last.pt --scene e8cf41e8 \
    --out demo.mp4 [--debug]                                       # scripted free-view rollout (keep local: NuRec data)
bash viewer/run_live.sh --ckpt $RV_WORK/checkpoints/student_mf_v3/last.pt   # geo mode read from geo.txt
```

`train.py` writes `feat.txt` and `geo.txt` next to the checkpoint; `distill.py`, `sample.py`, the demo and the
viewer read them. Results on 56 scenes: validation at the highest noise level fell from 0.287 to 0.261 (chase) and
0.337 to 0.307 (orbit) over 10000 steps; distilled 1-step / 2-step x0 error 0.0118 / 0.0064. The viewer runs at
11–17 fps (warp ~0.1 s, 1-step generation ~0.26 s per 8 frames): vehicle proxies are precomputed for every frame at
start-up (~12 s), and after a large view jump the Gaussian render of the new view seeds the context frame.

## 8. v0.4: lidar-tuned depth, layered Gaussian render

Measured against lidar on the two held-out scenes, the stock ReconDrive depth was the weak link of the v0.3
condition: the road 5 m ahead came out 1.35–1.87× too far (flat-ground geometry and lidar agree within 3%) and
varied a lot from frame to frame. v0.4 fixes the depth and how the keyframes are rendered; the generator is unchanged.

- **Depth head fine-tune** (`scripts/recondrive/finetune_depth.py`): only ReconDrive's depth head (32.7M) is trained,
  on the NuRec lidar of the 54 training scenes (L1 on log depth, 1.5–80 m, lidar seen through foreground objects
  dropped). Lidar supervises training only; inference stays camera-only. The aggregator tokens (the student's `rd`
  features) and the Gaussian appearance are untouched. 4000 steps, ~20 min.
- **Layered render** (`GaussianBackground.render`): the latest keyframe plus the vehicle proxies is rendered alone and
  the older keyframes only fill its holes, like the v0.2 point warp. Rendered together, Gaussians of keyframes up to
  1.5 s old sat in front of far structure.
- The depth head in use is recorded as `rd_depth.txt` next to the checkpoint (`train.py`, copied by `distill.py`);
  the demo and the viewer load it automatically. Without the file, or with `RV_RD_DEPTH` unset, the stock head is used.

Held-out scenes, share of lidar pixels within 25%:

| | 1–10 m | 10–20 m | 20–40 m | 40–80 m |
|---|---|---|---|---|
| ReconDrive depth, stock | 0.33 | 0.68 | 0.70 | 0.58 |
| ReconDrive depth, lidar-tuned | 0.95 | 0.88 | 0.83 | 0.82 |
| Geometry condition (v0.3: stock, keyframes together) | 0.51 | 0.38 | 0.31 | 0.21 |
| Geometry condition (v0.4: tuned, layered) | 0.83 | 0.63 | 0.53 | 0.43 |

The road ratio is now 0.98–0.99; median depth of the condition at 40–80 m is still 0.74× lidar (too close).

```bash
python scripts/recondrive/finetune_depth.py --out $RV_WORK/checkpoints/recondrive_depth
export RV_RD_DEPTH=$RV_WORK/checkpoints/recondrive_depth/last.pt
python scripts/student/prepare_gs.py --force                   # rebuild the gs latents (~2 h, overwrites v0.3's)
python scripts/student/train.py --geo --free_view --geo_src gs --feat dino+rd \
    --init $RV_WORK/checkpoints/student_v3/last.pt --p_corrupt 0.5 --p_drop_geo 0.1 \
    --steps 10000 --out $RV_WORK/checkpoints/student_v4      # ≈ 11.5 h
python scripts/student/distill.py --teacher $RV_WORK/checkpoints/student_v4/last.pt --steps 2500 \
    --out $RV_WORK/checkpoints/student_mf_v4                 # ≈ 4.5 h
bash viewer/run_live.sh --ckpt $RV_WORK/checkpoints/student_mf_v4/last.pt --steps 2
```

To regenerate v0.3's latents, run `prepare_gs.py --force` with `RV_RD_DEPTH` unset (the layered render applies to
both).

Results: validation loss at the highest noise level is the same as v0.3 (chase 0.261, orbit 0.306), but it does not
measure distant detail. In the free-view demo distant buildings, crosswalks and traffic-light poles are clearly
sharper and colours are closer to the inputs. Distilled 1-step / 2-step x0 error 0.0128 / 0.0063. Viewer: 1 step
runs at 11–13 fps but textures are noisy; 2 steps run at 9–10 fps (91–97% of real time) and are much cleaner, so use
`--steps 2`. The layered render costs a second rasterization: the condition step went from ~0.1 s to 0.12–0.46 s
per 8 frames.

## 9. Known issues

- DINOv3 must run in bf16 (fp16 overflows to NaN); its tokens are scaled ×4.8 to match DINOv2's statistics.
- Large drag rotations stretch near objects in the reprojection preview until generated frames arrive.
- Side views are still smeared, worst next to a wall or a passing car: the Gaussian condition itself is wrong there
  (visible in the viewer's inset), so the generator has nothing correct to follow.
- Tree crowns and sky edges stay blurry; distant structure is still rendered somewhat too close (median 0.74× at
  40–80 m). A moving car can leave a pink smear on the road.
- With 1-step MeanFlow the distant detail turns into blotchy noise; 2 steps are much cleaner.
- Below the trained pitch range (8°) the sky has no Gaussians and comes out dark.
- The viewer page title always says "MeanFlow 1 步", also when running with `--steps 2`.
