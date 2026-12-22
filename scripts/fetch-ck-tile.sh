#!/usr/bin/env bash
# Stage ck_tile headers recent enough for the CK flash attention instances on
# gfx11 targets other than gfx115x (ROCm 7.2.1's CK has no gfx11 path for the
# P*V WMMA of the qr_ks_vs pipeline). Prints the include dir to export as
# MISTRALRS_CK_TILE_INCLUDE before building with CANDLE_ROCM_ARCH=gfx11xx.
#
# Usage: scripts/fetch-ck-tile.sh [dest]   (default: ~/.cache/mistralrs-ck-tile)
set -euo pipefail

# rocm-libraries develop, validated on gfx1102 with ROCm 7.2.1's hipcc.
REV=6b1d0d3fe496e697fe95e5bbf6d738d0d76492e4
DEST=${1:-$HOME/.cache/mistralrs-ck-tile}
CK=projects/composablekernel

mkdir -p "$DEST/src"
cd "$DEST/src"
if [ ! -d .git ]; then
  git init -q
  git remote add origin https://github.com/ROCm/rocm-libraries.git
  git sparse-checkout set --no-cone "/$CK/include/ck_tile/" "/$CK/example/ck_tile/01_fmha/"
fi
git fetch -q --depth 1 --filter=blob:none origin "$REV"
git checkout -q FETCH_HEAD

# Same layout as a ROCm install: the 01_fmha example headers live in ck_tile/ops.
INC="$DEST/include"
rm -rf "$INC"
mkdir -p "$INC"
cp -r "$CK/include/ck_tile" "$INC/"
cp "$CK"/example/ck_tile/01_fmha/*.hpp "$INC/ck_tile/ops/"
echo "$INC"
