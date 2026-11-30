#!/usr/bin/env bash
# Watch the browser's download folder for the scenes in $RV_WORK/nurec_links.tsv (make_download_list.py), move each
# finished, size-checked .usdz into $NUREC_SCENES and run process_new_scenes.sh whenever new scenes arrived.
# Stops when every listed scene is processed. Pauses moving while the download drive has less than MIN_FREE_GB free.
# Usage: DOWNLOADS=/mnt/c/Users/<you>/Downloads bash scripts/nurec/watch_downloads.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
WORK=${RV_WORK:-$PWD/work}
SCENES=${NUREC_SCENES:-$WORK/nurec_scenes}
DL=${DOWNLOADS:?set DOWNLOADS to the browser download folder}
LIST=${LIST:-$WORK/nurec_links.tsv}
MIN_FREE_GB=${MIN_FREE_GB:-40}
INTERVAL=${INTERVAL:-120}

while true; do
  moved=0; left=0
  while IFS=$'\t' read -r url rel size; do
    id=$(basename "$rel" .usdz)
    [ -f "$WORK/student_cache/clipgt-$id/warp_done" ] && continue
    left=$((left + 1))
    dst="$SCENES/$rel"; src="$DL/$(basename "$rel")"
    [ -f "$dst" ] && continue
    [ -f "$src" ] || continue
    [ "$(stat -c %s "$src")" = "$size" ] || continue          # still downloading (or broken)
    free=$(df -BG --output=avail "$DL" | tail -1 | tr -dc 0-9)   # host drive (WSL's disk image grows there too)
    if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "$(date '+%F %T') low disk (${free} GB), waiting"; break; fi
    mkdir -p "$(dirname "$dst")" && mv "$src" "$dst" && moved=$((moved + 1)) && echo "$(date '+%F %T') moved $id"
  done < "$LIST"
  if [ "$left" -eq 0 ]; then echo "$(date '+%F %T') all listed scenes processed"; break; fi
  if [ "$moved" -gt 0 ]; then bash scripts/nurec/process_new_scenes.sh; fi
  sleep "$INTERVAL"
done
