#!/bin/sh
# Export the original tree and rebuild its attention module locally.
set -eu
dest=.dev/tmp/d3-main
[ ! -e "$dest" ] || { echo "$dest already exists" >&2; exit 1; }
mkdir "$dest"
git archive 5872dbca omlx setup.py pyproject.toml README.md | tar -xf - -C "$dest"
for ext in oqh sparse_index quant_matmul lowbit; do
    for f in "omlx/custom_kernels/$ext/"*.so "omlx/custom_kernels/$ext/"*.metallib; do
        cp "$f" "$dest/$f"
    done
done
.dev/run sh -c 'cd .dev/tmp/d3-main && python ../../build_attention.py build_ext --build-lib . --build-temp ./build'
