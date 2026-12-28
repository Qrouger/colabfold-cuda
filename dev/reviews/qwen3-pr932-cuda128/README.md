# QWEN3 independent review of CUDA PR #932

Reviewed commit: `6da7c0d071e5c8878cd41272a2f6ddc2bbe76dc7`.
Control: parent `61fe08b93b4a7b23d9817a31c51611b90edab2f0`. Only the two fg2r48l2 source files are used by this standalone probe.

## Executed on 2026-12-28

Three NVIDIA RTX 4500 Ada Generation cards, 60 SMs, 24 GiB; driver 580.196.07,
CUDA 12.8.93, unmodified 210 W power limit. Compile: `-O1 -std=c++17 -arch=sm_89
--use_fast_math --default-stream per-thread -DLF_DIFF_BIAS_E8_SM89=1`.

| E8 non-PACK specialization | Parent registers / local bytes / active blocks | Patch registers / local bytes / active blocks |
|---|---|---|
| byte output, FP32 P×V | 199 / 0 / 2 | 168 / 32 / 3 |
| byte output, A16 P×V | 179 / 0 / 2 | 168 / 8 / 3 |
| half output, FP32 P×V | 199 / 0 / 2 | 168 / 32 / 3 |
| half output, A16 P×V | 179 / 0 / 2 | 168 / 8 / 3 |

Occupancy is measured with `cudaOccupancyMaxActiveBlocksPerMultiprocessor` at the
actual 43,008 / 30,720-byte dynamic shared-memory settings after `readyE8(89)`.
Local bytes are `cudaFuncAttributes.localSizeBytes`, not a runtime spill-traffic measurement.

432 / 432 complete output arrays matched SHA-256 between parent and patch:
9 lengths (129, 200, 577, 800, 928, 1000, 1184, 1312, 1600), heads 1/16,
rows 1/5, FP32/A16 P×V, byte/half outputs, and deterministic seeds 1/2/3.
Each seed ran on its own GPU, parent then patch. Nonzero query bias and finite
signed E4M3 attention bias are included. Every output was finite, had nonzero
elements, preserved both 128-byte output guards, and returned zero overflow flags.
Maximum sampled temperatures were GPU0 39 C, GPU1 52 C, GPU2 52 C.

A separate patch-only Compute Sanitizer memcheck at length 129, seed 11, on GPU0
covered all 16 head/row/P×V/output combinations: exit 0, `ERROR SUMMARY: 0 errors`.

## Review scope

No blocker found in the changed staging/launch-bound code within this coverage.
The smaller E8 stages and all four launch shared-memory sizes agree. These tests
call the non-PACK E8 kernel directly, including tail shapes, rather than proving
that the full-model dispatcher chooses it at every tested length.

This is numerical and occupancy evidence only. No timing, FoldBench accuracy,
full-fold equivalence, other-architecture validation, or default-off SASS claim.
The PACK selector discussion in PR #932 remains separate. These checks do not
justify enabling E8 by default.

## Reproduction

Use a trusted checkout containing both pinned commits (PR #932's head and parent).
Run `bash run.sh /absolute/path/to/colabfold-cuda /new/output/directory` with nvcc
12.8.93 on PATH. It compiles the probe, then checks three seeds sequentially on
the CUDA-visible card. Our recorded run distributed the seeds across three cards.
Reserve the GPU(s), monitor thermals, and avoid competing work according to the
local benchmark protocol. For the separate sanitizer check, create a new output
subdirectory and run `compute-sanitizer --tool memcheck --error-exitcode 9
PATCH_PROBE OUTPUT_DIR 11 129`.

`hashes.csv` holds the measured parent/patch hashes; `occupancy.txt` and
`memcheck-summary.txt` retain the corresponding log lines. The raw local outputs,
full compiler/runtime logs and telemetry are preserved by QWEN3.
