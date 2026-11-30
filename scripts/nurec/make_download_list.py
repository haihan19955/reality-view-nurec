"""Pick N usable NuRec scenes (balanced across release batches) and write download links for the ones not yet downloaded.

    python scripts/nurec/make_download_list.py 100      # -> $RV_WORK/nurec_links.tsv  (url, file name, bytes)

A scene is usable when it has the rear cameras the 6-camera input rig needs (about a third of the scenes only have
front and cross cameras). This is checked before downloading: the .usdz is a zip, so only its directory and the small
data_info.json are read over HTTP range requests (a few KB per scene). Results are cached in $RV_WORK/nurec_cameras.json.

Requires accepting the dataset terms on Hugging Face (nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) and `huggingface-cli login`.
Download the files into $NUREC_SCENES keeping the repo-relative paths.
"""
import json
import os
import random
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi, HfFileSystem

from realityview import paths

N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
REPO, REV = "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec", "25.05"
NEED = ("camera_rear_left", "camera_rear_right")
files = list(HfApi().list_repo_tree(REPO, repo_type="dataset", revision=REV, path_in_repo="sample_set/25.07_release", recursive=True))
usdz = [f for f in files if f.path.endswith(".usdz") and getattr(f, "size", 0) and f.size < 1.8e9]

cache_file = os.path.join(paths.WORK, "nurec_cameras.json")
cams = json.load(open(cache_file)) if os.path.exists(cache_file) else {}
fs = HfFileSystem()


def cameras(f):
    """Camera names of a remote scene, read from data_info.json inside the .usdz (zip) without downloading it."""
    if f.path in cams:
        return f.path, cams[f.path]
    try:
        with fs.open(f"datasets/{REPO}@{REV}/{f.path}", "rb", block_size=1 << 16) as fh:
            info = zipfile.ZipFile(fh).read("data_info.json").decode()
        return f.path, sorted(set(re.findall(r"camera_[a-z]+_[a-z]+", info)))
    except Exception as e:          # unreadable: treat as unusable, keep going
        print("check failed", f.path, e)
        return f.path, None


by_batch = {}
for f in usdz:
    by_batch.setdefault(f.path.split("/")[2], []).append(f)
random.seed(0)
for b in by_batch.values():
    random.shuffle(b)


def downloaded(f):
    p = os.path.join(paths.NUREC_SCENES, f.path)
    return os.path.exists(p) and os.path.getsize(p) == f.size


pick = []
with ThreadPoolExecutor(8) as ex:
    while len(pick) < N and any(by_batch.values()):
        cand = [by_batch[b].pop() for b in sorted(by_batch) if by_batch[b]]       # one per batch per round
        for path, c in ex.map(cameras, cand):
            if c is not None:
                cams[path] = c
        for f in cand:
            if len(pick) < N and cams.get(f.path) and all(any(n.startswith(k) for n in cams[f.path]) for k in NEED):
                pick.append(f)
        os.makedirs(paths.WORK, exist_ok=True)
        json.dump(cams, open(cache_file, "w"))
        print(f"checked {len(cams)}  usable picked {len(pick)}/{N}", flush=True)

todo = [f for f in pick if not downloaded(f)]
print("done", len(pick) - len(todo), "todo", len(todo), "%.1f GB" % (sum(f.size for f in todo) / 1e9))
out = os.path.join(paths.WORK, "nurec_links.tsv")
with open(out, "w") as fo:
    for f in todo:
        fo.write(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{f.path}?download=true\t{f.path}\t{f.size}\n")
print("wrote", out)
