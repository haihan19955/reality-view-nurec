"""Fetch the small annotation files (object tracks, rig trajectories, calibration) of already-processed scenes straight
from the NuRec dataset with HTTP range reads (~6 MB per scene instead of the 1.5 GB .usdz), into
teacher/<scene>/nurec/. Useful when the .usdz was deleted before its annotations were kept.

    python scripts/nurec/fetch_annotations.py [--scenes id,...]

Uses the cached Hugging Face login (huggingface-cli login) for the gated dataset.
"""
import argparse
import glob
import os
import zipfile

from huggingface_hub import HfApi, HfFileSystem

from realityview import paths

REPO, REV = "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec", "25.05"
KEEP = ("sequence_tracks.json", "rig_trajectories.json", "data_info.json", "metadata.yaml", "pose_record.json", "map.xodr")

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", default=os.path.join(paths.WORK, "teacher"))
ap.add_argument("--scenes", default="")
args = ap.parse_args()


def main():
    todo = {}
    for d in sorted(glob.glob(os.path.join(args.teacher, "clipgt-*"))):
        uid = os.path.basename(d)[len("clipgt-"):]
        if args.scenes and not any(s in uid for s in args.scenes.split(",")):
            continue
        if not os.path.exists(os.path.join(d, "nurec", "sequence_tracks.json")):
            todo[uid] = d
    if not todo:
        print("nothing to fetch"); return
    files = HfApi().list_repo_tree(REPO, repo_type="dataset", revision=REV, path_in_repo="sample_set/25.07_release", recursive=True)
    where = {os.path.basename(f.path)[:-5]: f.path for f in files if f.path.endswith(".usdz")}
    fs = HfFileSystem()
    for uid, d in todo.items():
        if uid not in where:
            print("not in dataset:", uid); continue
        out = os.path.join(d, "nurec"); os.makedirs(out, exist_ok=True)
        with fs.open(f"datasets/{REPO}@{REV}/{where[uid]}", "rb", block_size=1 << 20) as fh:
            z = zipfile.ZipFile(fh)
            got = [n for n in KEEP if n in z.namelist()]
            for n in got:
                open(os.path.join(out, n), "wb").write(z.read(n))
        print(uid, "->", ", ".join(got), flush=True)


if __name__ == "__main__":
    main()
