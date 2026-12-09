#!/usr/bin/env bash
# Compile a .hip file into a build/ folder next to it, then run it on one GPU
# from the source file's folder.
#
# Usage: common/run.sh FILE.hip [DEVICE] [PROGRAM_ARGS...]
#   DEVICE defaults to 0:
#     0 = Radeon AI PRO R9700 (gfx1201)
#     1 = Radeon RX 7900 XTX  (gfx1100)
#     2 = Radeon RX 6900 XT   (gfx1030)
#
# The repo root is on the include path: write #include "common/bench.hpp".
set -euo pipefail

# Full path on purpose: the hipcc in .venv can't find the ROCm device library.
HIPCC=/opt/rocm/bin/hipcc
ARCHES=(gfx1201 gfx1100 gfx1030)

if [[ $# -lt 1 ]]; then
    echo "usage: $0 FILE.hip [DEVICE] [PROGRAM_ARGS...]" >&2
    exit 2
fi

src=$1
device=${2:-0}

if [[ ! -f $src ]]; then
    echo "error: no such file: $src" >&2
    exit 2
fi
if [[ ! $device =~ ^[0-2]$ ]]; then
    echo "error: DEVICE must be 0, 1 or 2, got: $device" >&2
    exit 2
fi

build_dir=$(dirname "$src")/build
out=$build_dir/$(basename "$src" .hip)
mkdir -p "$build_dir"

arch_flags=()
for arch in "${ARCHES[@]}"; do
    arch_flags+=("--offload-arch=$arch")
done

# Repo root on the include path, so any file can #include "common/...".
# Keep in step with the -I in .clangd, which tells the editor the same.
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

"$HIPCC" "${arch_flags[@]}" -I"$repo_root" "$src" -o "$out"

# Run from the source file's folder, so programs can open files next to them
# (like assets/cat.jpg). Relative paths in PROGRAM_ARGS resolve from there too.
cd "$(dirname "$src")"
HIP_VISIBLE_DEVICES=$device "./build/$(basename "$src" .hip)" "${@:3}"
