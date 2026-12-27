# RTX 4500 Ada one-channel cuBLAS experiment

Measured by QWEN3 (@Qrouger), 26 December 2026. Dispatch verification completed 27 December.

## Scope

Source pin 5cfd4795bce7cc3f19dd95675f96255bffc5e0cf, cpp 953596d33cbb49d5d287353e42bcfdf56028f938. RTX 4500 Ada, 60 SM, 210 W, cuBLAS 12.8.4.1. OpenBind-0, 1000 tokens, recycles 10, samples 5, steps 200, seed 1, --no-fp8. The four Bench7 input checksums passed.

The patch is a diagnostic toggle against that source pin. QWEN3_PLAN=0 keeps baseline dispatch, 1 selects NT, 2 selects TN, 3 selects both. Eligibility is restricted to contiguous 1008 cubed BF16 products with batch 128 on sm_89. Batch 64 stays unchanged. No general threshold recommendation.

## Measurements

Four separate cold processes in mode order 3, 0, 0, 3. All three GPU locks held. GPU 1 and 2 verified idle throughout, with temperature and clocks sampled. Each process generated 19 files, all byte-identical across four processes and to the original baseline profile. All five samples, confidence files and rankings were compared with matching output names. No redo or nonfinite indication in the logs.

Mean total reduction 1.945%, trunk reduction 2.263%. The two paired total reductions were 1.882% and 2.007%. Busy clocks differ, so timing includes the hardware's response. These are cold-process screens. A three-call warm control was stopped at the local precautionary 85 C threshold. This does not establish a warm Bench7 score or broad accuracy equivalence.

Columns in the timing vectors below are trunk, diffusion, confidence and total milliseconds. The directory labels encode process index and mode. No files differed from the baseline profile.

```text
0-3 peakC 82 busy MHz/W 2297.1 206.4 diff vs baseline profile []
[28280.6, 6335.7, 1165.4, 35904.5]
1-0 peakC 83 busy MHz/W 2260.1 207.2 diff vs baseline profile []
[28938.3, 6344.5, 1186.5, 36593.2]
2-0 peakC 82 busy MHz/W 2281.7 208.0 diff vs baseline profile []
[28944.1, 6308.7, 1187.0, 36563.7]
3-3 peakC 82 busy MHz/W 2305.4 205.9 diff vs baseline profile []
[28292.2, 6248.1, 1165.8, 35829.8]
[1] [0] cold saving ms 657.7 8.8 21.1 688.7 percent 2.273 0.139 1.778 1.882
[2] [3] cold saving ms 651.9 60.6 21.2 733.9 percent 2.252 0.961 1.786 2.007
[1, 2] [0, 3] cold saving ms 654.8 34.7 21.15 711.3 percent 2.263 0.548 1.782 1.945
```

A separate profile of mode 3 confirmed 592 launches per direction of BF16 128x64 kernels. Baseline had 614 launches per direction of BF16 64x64. The remaining 22 template contractions per direction use batch 64. An eager diagnostic with --stages confirmed 592 batch-128 plus 22 batch-64 cuBLAS calls, all at dimension 1008. With CUDA graphs the host log sees only 124 plus 4 per direction, which is not the number of GPU launches.

## Patch against the pinned source

This research branch stores the tested patch as evidence. Apply the following diff to af3/src/tricontract.cuh in the source pin above and build with bash build.sh af3 --archs=89. Run with QWEN3_PLAN set in the process environment. The compiler metadata was

```text
sm_89 --threads 0 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 -Xptxas --split-compile=0 11e1b71465d345f6 splitdefault    c01e86d1a05515d8
```

```diff
--- a/af3/src/tricontract.cuh
+++ b/af3/src/tricontract.cuh
@@ -101,7 +101,16 @@
                       __nv_bfloat16* Cm, int ldc, long long sC, int batch) {
   const float zero = 0.f;
   const int tile = bf16Tile(m, nn, k, lda == ldb && ldb == ldc ? lda : 0, batch);
-  if (tile || (double)m * nn * k >= oneChannelFrom()) {
+  // Local paired experiment. The default retains the original dispatch.
+  static const int testPlan = [] {
+    const char* mode = std::getenv("QWEN3_PLAN");
+    return mode ? std::atoi(mode) : 0;
+  }();
+  const bool match = m == 1008 && nn == m && k == m && lda == m && ldb == m && ldc == m
+    && sA == m*m && sB == sA && sC == sA && batch == 128 && ccOf() == 89;
+  const bool trial = match && ((ta == CUBLAS_OP_N && tb == CUBLAS_OP_T && (testPlan & 1))
+    || (ta == CUBLAS_OP_T && tb == CUBLAS_OP_N && (testPlan & 2)));
+  if (trial || tile || (double)m * nn * k >= oneChannelFrom()) {
     struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; uint32_t al[4]; bool ok; };
     static LF_TLS cublasLtHandle_t lt = nullptr;
     static LF_TLS std::map<std::tuple<int, int, int, int, int, int, int, int, long long, long long, long long, int>, Plan> plans;
```

## Next validation

Coordinate with RDK's 3577fb49 selector rather than infer equivalence to its explicit tiles. Record algorithm identity at 1408 and branch boundaries at 352/360 and 600/601. Evaluate 730, 1000 and 1144 with the same input and precision controls. Kernel timings and synthetic bit equality cannot substitute for full-job validation.
