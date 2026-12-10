# DSV4.1 source-layer optimization validation

The Ascend 950 source-layer paths combine C2 projection, materialize attention
Q during Index-Q packing, quantize activations directly into the GEMM scale
layout, and use 128-token C1 index pages. They build on the dense page-row,
candidate count, and compressed KV/Index-K optimizations. Simulator, MegaMoE
and the DSpark verify-tail algorithm are unchanged.

## Enable

Keep the serving and benchmark parameters fixed between runs. Set these before
starting the server and capturing graphs:

```bash
export SGLANG_OPT_NPU_DSV41_DENSE_MQA_PARALLEL_ROWS=1
export SGLANG_OPT_NPU_DSV41_FUSED_KV_PREPARE=1
export SGLANG_NPU_DSV41_C1_TILELANG_BLOCK_MAX=1
export SGLANG_OPT_NPU_DSV41_PACKED_C2_SOURCE=1
export SGLANG_OPT_NPU_DSV41_FUSED_Q_OUTPUT=1
export SGLANG_OPT_NPU_DSV41_FUSED_MXFP8_QUANT=1
export SGLANG_OPT_NPU_DSV41_C1_PAGE128=1
# Existing algorithm-1 quantizer when the MHC handoff is enabled:
export SGLANG_NPU_DSV41_QKV_PACK_MXFP8=1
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

| Path | Result in the trace | Scope and fallback |
| --- | --- | --- |
| Packed C2 source | Replace separate head-weight GEMM + `CompressorV2` with a 1056-wide BF16-to-FP32 GEMM, head-weight cast, and pair-pooling kernel | Ratio 2, split DSA, decode/verify, BF16 ND weights, request-scoped CYCLE state. CP, replay-only layers and unsupported state layouts use the original path. |
| Fused Q output | Remove the separate attention-Q `Slice`/contiguous copy | The existing Index-Q RoPE/FP4 kernel also writes the 64×512 BF16 attention Q. Other shapes use the original copy. |
| Packed MXFP8 scales | Replace `DynamicMxQuant` plus scale `Transpose` with one `mxfp8_quant_mn_major` kernel | Engram WKV and QKV fallback, algorithm 0, contiguous BF16, width divisible by 256. Existing staged MXFP8 inputs remain first choice. Algorithm 1 uses the existing `QKV_PACK_MXFP8` path. DSpark main projection keeps its previous quantizer. |
| C1 page128 | Halve the number of C1 index-page table entries; select DeepGEMM's page128 dense/sparse kernels | Packed C1 pool, CP=1, no disaggregation, full-page size divisible by 128. C2 keeps its previous page size. Eager, decode/verify and prefill graph metadata follow the allocated pool. |

The new switches default to 0. Change them before starting the server; restart
and recapture graphs for each A/B configuration. Page128 also changes the cache
allocation. The packed C2 runtime logs `packed C2 source selected`, or a fallback
reason with its row/window geometry. Compatible weight reloads update packed
weights in place so captured addresses stay valid.

Index-Q scale transpose in dense MQA remains: the sparse C1 consumer requires
contiguous scales, while dense MQA uses a different layout. Layer 14's standalone
RMSNorm and MHC/Engram work also remain. Kernel removal counts are therefore not
an end-to-end latency prediction.

## Device correctness and kernel latency

Run from the repository root in the Ascend serving environment:

```bash
bash test/manual/kernels/validate_dsv41_source_layers.sh
```

The script stops on the first failed check. It runs page mapping and source
dispatch tests, C1/C2/candidate NPU graph tests, then these device comparisons:

- Compressed KV/Index-K: complete cache bytes, normalized latents, padding and
  updated positions/slots; C1 BF16 GEMM uses a numerical tolerance.
- C2: native `CompressorV2` and head GEMM versus the packed path, including
  8×4 verify, odd starts, ring wrap, ragged lengths, rejected drafts, idle rows,
  all state banks, and weight reload followed by replay of the original graph.
- Q output: exact BF16 Q, FP4 Index-Q and scale bytes for 0/1/8/32/64 rows,
  int32/int64 positions and replay with new values.
- MXFP8: exact CANN algorithm-0 FP8 bytes and exponents, DeepGEMM outputs,
  graph replay, zero/subnormal/NaN/Inf cases, and widths 1280/5120/6144/15360.

Each microbenchmark prints baseline and optimized graph timings. Run the
correctness checks before accepting those timings. The quantization script
rejects a fallback instead of reporting a false optimized result.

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
ownership/write coverage, packed weight lifetime, page mapping and trace
analysis. NPU compilation, numerical parity, graph replay and performance
require the serving device environment. The local implementation was prepared
on macOS without an NPU; device checks must run before a performance result is
reported.
