# DSV4.1 source-layer optimization validation

The Ascend 950 decode/verify paths optimize dense page-row preparation,
candidate block counts, and compressed KV/Index-K preparation. Simulator and
MegaMoE are unchanged.

## Enable

Keep the serving and benchmark parameters fixed between runs. Set these before
starting the server and capturing graphs:

```bash
export SGLANG_OPT_NPU_DSV41_DENSE_MQA_PARALLEL_ROWS=1
export SGLANG_OPT_NPU_DSV41_FUSED_KV_PREPARE=1
export SGLANG_NPU_DSV41_C1_TILELANG_BLOCK_MAX=1
```

These paths use the existing configuration:

```bash
export SGLANG_NPU_DSV41_SPLIT_DSA_PROJECTION=1
export SGLANG_NPU_DSV41_C1_DEEPGEMM_INDEXER=1
export SGLANG_NPU_DSV41_C2_DEEPGEMM_INDEXER=1
export SGLANG_NPU_DSV41_C1_PAGED_CANDIDATES=1
```

Fused KV preparation requires the 288-byte FP4 compressed cache, packed Index-K
cache, and BF16 ND weights. The runtime logs selection or fallback once per
layer. A C1 projection can use BF16 DeepGEMM even if the subsequent KV layout
guard falls back. Set `SGLANG_OPT_NPU_DSV41_FUSED_KV_PREPARE=0` to restore both
the original projection and KV preparation. Set the parallel-rows switch to 0
to restore serial row preparation. The candidate-count fusion is part of the
existing TileLang block-max path; setting its switch to 0 selects the Torch
reference implementation.

## Device correctness and kernel latency

Run from the repository root in the Ascend serving environment:

```bash
bash test/manual/kernels/validate_dsv41_source_layers.sh
```

The script runs candidate/dense NPU graph tests, checks the fused KV pipeline
against the original implementation, then reports KV and dense-row graph
timings. The KV check compares complete compressed and Index-K cache bytes and
pre-RoPE latents, updates graph input values/positions/slots, and exercises
live/padding/live rows. C1 GEMM is compared separately against the original
linear projection with BF16 tolerance. Device parity must be established
before using the latency results.

## End-to-end profiling

Capture a fresh SGLang trace using the same batch size, sequence lengths,
sampling, simulated acceptance length, logprob and graph settings as the
reference. Compare zero-based layers 2, 8, 14, 20 and 24:

```bash
python test/manual/profiling/analyze_dsv41_source_layers.py \
  --input /path/to/optimized/trace_view.json \
  --reference /path/to/vllm/trace.json \
  --output /path/to/source-layer-comparison.json \
  --max-regression-us 0
```

The analyzer excludes simulator and MegaMoE from compute totals by default,
separates main-stream and side-stream work, and discards partial rounds. Layer
elapsed windows still include simulator time. The threshold exits nonzero if
any selected layer's main-stream compute exceeds the reference. Also compare
step elapsed time and decode latency to measure the end-to-end benefit.

CPU tests cover runtime contracts, candidate selection bounds, dense-row
ownership/write coverage and trace analysis. NPU compilation, numerical parity
and performance require the serving device environment; CPU results do not
establish those properties. CompressorV2 and the WQ-B contiguous copy remain
unchanged.
