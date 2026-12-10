#!/usr/bin/env bash
# Run in the Ascend 950 serving environment, from any working directory.
# Optional arguments compare a newly captured SGLang trace against vLLM.
set -euo pipefail

if [[ $# != 0 && $# != 2 ]]; then
  echo "Usage: bash $0 [optimized_sglang_trace vllm_trace]" >&2
  exit 2
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
export PYTHONPATH="${repo_root}/python${PYTHONPATH:+:${PYTHONPATH}}"
python_bin=${PYTHON:-python}

"${python_bin}" -m pytest -q \
  "${repo_root}/test/registered/npu/basic_function/speculative_inference/test_npu_dsv41_source_dispatch.py" \
  "${repo_root}/test/registered/npu/basic_function/speculative_inference/test_npu_dsv41_index_page128.py" \
  "${repo_root}/test/registered/npu/basic_function/speculative_inference/test_npu_dsv41_c1_mqa.py" \
  "${repo_root}/test/registered/npu/basic_function/speculative_inference/test_npu_dsv41_c2_mqa.py" \
  "${repo_root}/test/registered/npu/basic_function/speculative_inference/test_npu_dsv41_candidate_block_max.py"
"${python_bin}" "${repo_root}/test/manual/kernels/check_dsv41_kv_prepare.py"
"${python_bin}" "${repo_root}/test/manual/kernels/check_dsv41_c2_source.py"
"${python_bin}" "${repo_root}/test/manual/kernels/check_dsv41_q_output.py"
"${python_bin}" "${repo_root}/test/manual/kernels/check_dsv41_mxfp8_quant.py"
"${python_bin}" "${repo_root}/test/manual/kernels/bench_dsv41_dense_mqa_rows.py"

if [[ $# == 2 ]]; then
  "${python_bin}" "${repo_root}/test/manual/profiling/analyze_dsv41_source_layers.py" \
    --input "$1" --reference "$2" --max-regression-us 0
fi
