#!/bin/sh
set -eu
rev=5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f
here=.dev/d17
base="$here/base"
mkdir -p .dev/results/d17
git diff --exit-code "$rev" -- omlx/admin/benchmark.py omlx/eval
if [ ! -e "$base" ]; then
    mkdir "$base"
    git archive "$rev" omlx > "$here/source.tar"
    tar -xf "$here/source.tar" -C "$base"
    rm "$here/source.tar"
    for k in attention lowbit oqh quant_matmul sparse_index; do
        src="omlx/custom_kernels/$k"
        if [ "$k" = attention ]; then src=.dev/lib/main; fi
        cp "$src"/*.so "$src"/*.metallib "$base/omlx/custom_kernels/$k/"
    done
fi
test -f "$base/omlx/_version.py"
for k in attention lowbit oqh quant_matmul sparse_index; do
    src="omlx/custom_kernels/$k"
    if [ "$k" = attention ]; then src=.dev/lib/main; fi
    for f in "$src"/*.so "$src"/*.metallib; do
        cmp "$f" "$base/omlx/custom_kernels/$k/${f##*/}"
    done
done
