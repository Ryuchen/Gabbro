#!/bin/sh
set -eu
for size in "$@"; do
  tag=submit$size
  log=.dev/logs/opt-$tag.log
  if [ "$size" = 0 ]; then
    .dev/run python -u .dev/gpu/run.py "$tag" --profiles novel_en --modes 1 --reps 4 --length 1025 --tokens 128 >"$log" 2>&1
  else
    .dev/run env MLX_MAX_MB_PER_BUFFER="$size" MLX_MAX_OPS_PER_BUFFER=128 python -u .dev/gpu/run.py "$tag" --profiles novel_en --modes 1 --reps 4 --length 1025 --tokens 128 >"$log" 2>&1
  fi
  tail -4 "$log"
done
