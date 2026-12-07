# DSV4.1 Ascend P0-3

本版基于 `origin/dsv41-perf-1202` 的 `7809a7537fd0` 实现
[issue #7 的 P0-3](https://github.com/AkiYangDev/sglang/issues/7)。

## 实现范围

- A5/950 的 C1/C2 indexer 使用 DeepGEMM-Ascend paged MQA 和 DeepSelect，
  包括完整 top-k、候选 block 发布、稀疏候选重评分。Kernel 返回逻辑压缩位置；
  FlashMLA 路径保留性能分支的物理地址转换，MQSMLA 路径使用其 compressed page table。
- C1/C2 index K 使用整页 FP4 数据段和 E8M0 scale 段。C2 另有持久 blocked
  companion；在首个 query chunk 的输入准备 kernel 中复制全部新增 slot。
  Q scale 配对/转置、head weight 缩放与 blocked 写入合为一次 launch。
  bounded-tail Prefill 在完整 source pass 后单独转换一次全部新增 K；tail 不重复
  转换，固定形状的 tail 图也不绑定随完整 prompt 变化的 slot 数组。
- Metadata 按 query position 计算因果边界。短 Verify 窗口每次共享一个请求的
  page-table load；长 Prefill 保持 token 并行，按 128 MiB logits 预算分块。
  页号转换、chunk offset 和短 slots 的 padding 合入同一个 kernel。
  同一 forward 的多个 indexer 层共享行 metadata 和 dense schedule；每次 eager
  forward、graph warmup/capture 开始时重建。Prefill 页表计划超过 16 MiB 时按块生成。
  Decode/Verify 捕获每次调用新建的 sparse FIRST schedule，重放时重新读取 K。
- 候选长度归约和逻辑索引恢复分别使用一次 Triton launch；block 最大分数与
  有效 block 数一起计算。候选源产生的有效长度在适用的后续层直接复用。
- PD 传输包括 companion、全页字节数和 PP 层映射。bootstrap 与 Mooncake
  REGISTER 同时检查 cache layout；显存预算包含额外 C2 index K。
- C2 将 BF16 score/KV 权重打包，在一个 DeepGEMM GEMM 中产生 FP32 输出，
  然后执行 projected compressor。先读取全部压缩 pair，再回写 ring 尾部，
  保留长 Prefill 的历史、Verify 回退状态和 padding bank。完成数量计算合入
  pooling，输出由 kernel 完整写入，去掉外部 Torch 计算链和重复清零。

## 使能

在原有、已验证可运行的 DSV4.1 A5 启动命令前设置：

```bash
export SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER=1
export SGLANG_OPT_NPU_DSV41_C2_FUSED_PROJECTION=1
# 随后执行原有 SGLang server 启动命令。
```

两个开关默认都是 `False`，可以分别测量。关闭开关后重启服务恢复原路径。
Indexer 开关改变缓存布局，PD 的 Prefill/Decode 两端必须一致并一起重启。
上述小算子优化随对应开关使能，不增加新的开关。

Indexer 目前使用 eager Prefill 和 graph Decode/Verify；不要配置
`--cuda-graph-backend-prefill=breakable`。HiCache、KV host offload 不支持该缓存；
PD Decode 使用 `--disaggregation-decode-retraction-backup none`。
本版 DeepInfer indexer 要求 CP=1、DCP=1，PD 两端使用一致的缓存布局。
关闭该开关时保留性能分支已有的 CP/DCP 路径。

Dense MQA 支持 128 维、4 至 64 个 query heads（4 的倍数）。Sparse MQA 最多
32 heads，candidate block 为 8/16，候选容量必须填满完整 index pages，最多
16384 compressed tokens。C2 fused projection 支持 BF16 `[T,5120]` 和两组
`[512,5120]` 权重，其他形状保留原 compressor 路径。每个融合投影额外保存
10 MiB 打包权重。

## 外部依赖

使用已有的 A5 CANN、torch_npu、Triton-Ascend 和 sgl-kernel-npu 环境，另安装
Ascend 版本的 DeepGEMM/DeepSelect。两个 DeepGEMM 发行版的 Python 名都叫
`deep_gemm`，本实现会检查 NPU API，拒绝加载 CUDA 版本。

本次核对的版本：

- [DeepGEMM-Ascend v0.1.6 / fd5d22d](https://github.com/deepseek-ai/DeepGEMM-Ascend/commit/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7)
- [DeepSelect / bfa4507](https://github.com/deepseek-ai/DeepSelect/commit/bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18)
- sgl-kernel-npu 的 `indexer_prologue_k_dsl` 需要支持 `storage_mode=1` 和
  `combined_block_size`。

接口依据为 [SGLang PR #113](https://github.com/randgun/sglang/pull/113) 和
[vLLM-Ascend PR #24482](https://github.com/vllm-project/vllm-ascend/pull/24482)。
本版统一采用 paged MQA，避免 flattened Prefill 的跨请求候选偏移问题。

## 本地与上机验证

完整 SGLang 开发环境中的 CPU 回归：

```bash
PYTHONPATH=python python -m pytest -q \
  test/registered/unit/npu/attention/test_npu_dsv41_mqa.py \
  test/registered/unit/npu/attention/test_npu_dsv41_candidates.py \
  test/registered/unit/npu/attention/test_npu_dsv41_mqa_prepare.py \
  test/registered/unit/npu/test_dsv41_c2_projection.py \
  test/registered/unit/npu/mem_cache/test_npu_dsv41_index_cache.py \
  test/registered/unit/disaggregation/test_pd_kv_layout.py \
  test/registered/unit/npu/graph_runner/test_dsv4_prefill_graph_metadata.py

PYTHONPATH=python python test/manual/kernels/bench_npu_dsv41_c2_projection.py \
  --device cpu --output /tmp/p03-c2-cpu.json
PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_mqa_prepare.py \
  --cpu-check --output /tmp/p03-prepare-cpu.json
```

A5 上运行数值、图重放和微基准：

```bash
PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_p03.py \
  --output /tmp/p03-indexer.json
PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_p03.py \
  --context 131072 --sample-rows 2 --benchmark --output /tmp/p03-indexer-long.json
PYTHONPATH=python python test/manual/kernels/bench_npu_dsv41_c2_projection.py \
  --output /tmp/p03-c2.json
PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_mqa_prepare.py \
  --output /tmp/p03-prepare.json --profile-dir /tmp/p03-prepare-traces
```

Indexer 脚本检查独立 FP4 反量化参考、逻辑 top-k、候选范围、blocked cache
增量写入、BS64 Decode/Verify4，以及 graph replay 中变化的 cu_q、长度、页表、
K 和候选，并对候选处理和页表准备分段计时。C2 脚本检查 FP32 投影、BF16
pooling、ring wrap、图重放及单/双 GEMM 耗时；完整链路计时比较融合投影加
pooling/writeback 与 CANN `compressor_v2`，共同的 RMSNorm/RoPE 不计入两侧。
输入准备脚本无需 DeepGEMM/DeepSelect，独立比较融合 kernel 与分开的 Torch
计算和 cache copy，覆盖非连续输入、空 query、新增 slots 多于首 chunk、
不同页大小及变化输入的 graph replay，输出 eager/graph 耗时和可选 trace。
缺少 NPU/依赖会使上机验证失败，不会记为通过。

服务级验收仍需使用同一 checkpoint、并发和输入长度分别运行两个开关的开/关
组合，比较生成质量、ITL/吞吐、显存、PD 传输和 prefix reuse。
微基准输出不等于端到端收益。

## 与 issue 文字的差异

公开的 [ad99060](https://github.com/linfeng-yuan/vllm-ascend/commit/ad99060)
融合两组 512 维投影，输出宽度是 **1024**，本实现使用相同维度；issue 写的
1056 未作为接口使用。`ef703d4` 的公开链接返回 404，API 返回 422，无法核对
MegaCompressor 的私有接口。本版在 SGLang 内实现了兼容现有 FP32 cycle-bank
协议的 projected compressor，不依赖该接口。

本机为 macOS，未执行 NPU 编译、数值和性能验收。本地七个直接 CPU 测试文件
共 48 项测试、5 个 subtests 通过；使用隔离导入绕过本机缺少的可选依赖。
C2 的 3 个 CPU 完整链路场景误差为 0，输入准备的 22 个 CPU 参考场景通过。
Pool/PD 隔离 harness 的 13 项检查通过，覆盖分配预算、物理行宽、REGISTER
兼容和不支持的重排；其中 2 项布局检查也包含在上述七个测试文件中。

Kernel registry 的 656 个条目、P03 的 CPU/NPU capability 选择和 lazy resolve
检查通过；CI 注册检查、isort、Ruff、Python AST 和 `git diff --check` 通过。
