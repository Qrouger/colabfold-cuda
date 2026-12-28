#!/bin/bash
set -euo pipefail
repo=$1
out=$2
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
out=$(cd "$out" && pwd)
patch=6da7c0d071e5c8878cd41272a2f6ddc2bbe76dc7
for arm in base patch; do
  rev=$patch; smem=30720
  if [ "$arm" = base ]; then rev="$patch^"; smem=43008; fi
  mkdir "$out/$arm"
  for file in fg2r48l2.h fg2r48l2_tu.cu; do
    git -C "$repo" show "$rev:af3/src/$file" > "$out/$arm/$file"
  done
  nvcc -O1 -std=c++17 -arch=sm_89 --use_fast_math --default-stream per-thread -DLF_DIFF_BIAS_E8_SM89=1 -DREVIEW_SMEM=$smem -I"$out/$arm" -Xptxas=-v "$here/probe.cu" -o "$out/$arm/probe" > "$out/$arm/build.log" 2>&1
  for seed in 1 2 3; do
    mkdir "$out/$arm/seed$seed"
    "$out/$arm/probe" "$out/$arm/seed$seed" "$seed" > "$out/$arm/seed$seed/run.log" 2>&1
  done
done
python3 - "$out" <<'CHECK'
from pathlib import Path
import hashlib,sys
r=Path(sys.argv[1]);count=0
for seed in range(1,4):
 a=r/'base'/f'seed{seed}';b=r/'patch'/f'seed{seed}'
 fs=list(a.glob('*.bin'));assert len(fs)==144
 for f in fs:
  assert f.read_bytes()==(b/f.name).read_bytes(),f.name
  count+=1
print(count,'parent/patch output arrays identical')
CHECK
