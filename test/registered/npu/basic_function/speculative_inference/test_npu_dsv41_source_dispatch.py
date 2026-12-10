"""Runtime dispatch and token ownership for packed C2 source projections."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.hardware_backend.npu.attention import (
    ascend_dsv4_backend as backend_module,
)
from sglang.srt.hardware_backend.npu.dsv4 import dsv41_c2_source as source
from sglang.srt.hardware_backend.npu.dsv4.dsv41_dsa_projection import PreparedIndexQ
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


def fixture():
    fm = SimpleNamespace(dsv41_cp_kv_lens=None)
    pool = object()
    backend = SimpleNamespace(
        forward_metadata=fm,
        token_to_kv_pool=SimpleNamespace(_get_state_pool=Mock(return_value=pool)),
        tail_source_kv_layer_id=None,
        _dsv41_query_row_count=lambda _: 6,
        _low_ratio_compress=Mock(return_value=("latent", "rope")),
        _low_ratio_index_topk=Mock(),
    )
    layer = SimpleNamespace(
        layer_id=2, compress_ratio=2, compressor=object(), indexer=object()
    )
    mode = SimpleNamespace(
        is_idle=lambda: False, is_decode=lambda: False, is_target_verify=lambda: True
    )
    batch = SimpleNamespace(encoder_swa_replay=False, forward_mode=mode)
    x = torch.randn(8, 5120, dtype=torch.bfloat16)
    projection = source.PackedSource(torch.randn(8, 1056))
    return backend, layer, batch, x, projection


@pytest.mark.parametrize(
    "bypass", (None, "prefill", "replay", "tail", "cp", "c1", "disabled", "unsupported")
)
def test_projection_preflight_precedes_gemm(monkeypatch, bypass):
    backend, layer, batch, x, projection = fixture()
    supports = Mock(return_value=bypass != "unsupported")
    project = Mock(return_value=projection)
    monkeypatch.setattr(source, "supports_source_state", supports)
    monkeypatch.setattr(source, "project_packed_source", project)
    monkeypatch.setattr(
        backend_module, "decode_fast_path_enabled", lambda _: bypass != "disabled"
    )
    monkeypatch.setattr(backend_module, "is_npu_arch35", lambda: True)
    if bypass == "prefill":
        batch.forward_mode.is_target_verify = lambda: False
    elif bypass == "replay":
        batch.encoder_swa_replay = True
    elif bypass == "tail":
        backend.tail_source_kv_layer_id = layer.layer_id
    elif bypass == "cp":
        backend.forward_metadata.dsv41_cp_kv_lens = object()
    elif bypass == "c1":
        layer.compress_ratio = 1
    result = backend_module.LowRatioCompressAscendBackendMixin.project_low_ratio_source(
        backend, layer, x, batch
    )
    if bypass is None:
        assert result is projection
        project.assert_called_once_with(layer, x)
        assert supports.call_args.args[0].shape == (6, 5120)
        assert supports.call_args.args[0].data_ptr() == x.data_ptr()
    else:
        assert result is None
        project.assert_not_called()


@pytest.mark.parametrize("skip", (None, "replay", "tail", "disabled"))
def test_compressor_receives_live_rows_and_indexer_keeps_weights(skip):
    backend, layer, batch, x, projection = fixture()
    if skip == "replay":
        batch.encoder_swa_replay = True
    elif skip == "tail":
        backend.tail_source_kv_layer_id = layer.layer_id
    q = PreparedIndexQ(
        torch.zeros(8, 32, 64, dtype=torch.uint8),
        torch.zeros(8, 32, 2, 2, dtype=torch.uint8),
        projection.head_weights.to(torch.bfloat16),
    )
    backend_module.LowRatioCompressAscendBackendMixin.forward_low_ratio_sources(
        backend,
        layer=layer,
        x=x,
        q_lora=None,
        positions=torch.arange(8),
        forward_batch=batch,
        index_q_b=q,
        source_projection=projection,
        run_compressor=skip != "disabled",
    )
    if skip is None:
        args, kwargs = backend._low_ratio_compress.call_args
        assert args[1].shape[0] == 6
        assert kwargs["source_projection"].packed.shape == (6, 1056)
        assert (
            kwargs["source_projection"].packed.data_ptr()
            == projection.packed.data_ptr()
        )
    else:
        backend._low_ratio_compress.assert_not_called()
    args, kwargs = backend._low_ratio_index_topk.call_args
    assert args[1] == ("latent" if skip is None else None)
    assert kwargs["index_q_b"].weights.shape == (6, 32)
    torch.testing.assert_close(
        kwargs["index_q_b"].weights, q.weights[:6], atol=0, rtol=0
    )
