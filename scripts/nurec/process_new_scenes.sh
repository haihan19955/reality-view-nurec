#!/usr/bin/env bash
# Full data pipeline for every downloaded NuRec scene that is not processed yet. Each step skips finished work, so the
# script can be re-run after new scenes are downloaded or after an interruption.
#   chase + rig inputs -> orbit tracks -> Difix clean-up -> latents / features -> point-cloud warps
# Usage: bash scripts/nurec/process_new_scenes.sh
# Optional: DELETE_USDZ=1 removes each .usdz once its scene is fully cached (saves ~1.6 GB per scene; the training
# cache does not need it, but re-rendering does).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
WORK=${RV_WORK:-$PWD/work}
SCENES=${NUREC_SCENES:-$WORK/nurec_scenes}
PY=${PYTHON:-python}                  # torch environment (Difix, caches)
RPY=${RENDER_PYTHON:-$PY}             # environment with grpcio for the NuRec client (pip install -e .[nurec])

step() { echo "== $(date '+%F %T') $*"; }

step teacher; PYTHON=$RPY bash scripts/nurec/render_all_teacher.sh
step orbit;   PYTHON=$RPY bash scripts/nurec/render_all_orbit.sh
step difix;   $PY -W ignore scripts/nurec/clean_teacher.py --fp16
step prepare; $PY -W ignore scripts/student/prepare.py

# the small annotation files (object tracks, rig, calibration; ~6 MB) next to the teacher frames: the warp step moves
# tracked objects with them, and they survive DELETE_USDZ
step annotations
for S in $(find "$SCENES" -name "*.usdz"); do
  id=$(basename "$S" .usdz)
  out="$WORK/teacher/clipgt-$id/nurec"
  [ -d "$WORK/teacher/clipgt-$id" ] && [ ! -f "$out/sequence_tracks.json" ] || continue
  $PY - "$S" "$out" <<'EOF'
import os, sys, zipfile
z, out = zipfile.ZipFile(sys.argv[1]), sys.argv[2]
os.makedirs(out, exist_ok=True)
for n in ("sequence_tracks.json", "rig_trajectories.json", "data_info.json", "metadata.yaml", "pose_record.json", "map.xodr"):
    if n in z.namelist():
        open(os.path.join(out, n), "wb").write(z.read(n))
EOF
done

step warp;    $PY -W ignore scripts/student/prepare_warp.py

if [ "${DELETE_USDZ:-0}" = 1 ]; then
  for S in $(find "$SCENES" -name "*.usdz"); do
    id=$(basename "$S" .usdz)
    [ -f "$WORK/student_cache/clipgt-$id/warp_done" ] && [ -f "$WORK/teacher/clipgt-$id/nurec/sequence_tracks.json" ] || continue
    rm -f "$S" && echo "deleted $S (annotations kept)"
  done
fi
step done
du -sh "$WORK/teacher" "$WORK/student_cache"
