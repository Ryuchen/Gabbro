#!/bin/sh
set -eu
for size in "$@"; do
 tag=d4op$size
 if [ "$size" = default ]; then
    setting=""
 else
    setting=MLX_MAX_OPS_PER_BUFFER=$size
 fi
 .dev/run env PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 $setting python -u .dev/gpu/run.py "$tag" --tokens 128 --profiles code_python --modes 1 2 --reps 3 >".dev/logs/$tag.log" 2>&1
 echo "$tag"
 tail -8 ".dev/logs/$tag.log"|cut -c1-90
done
