"""Static verify epilogue: captured accepted-token logprobs."""

from types import SimpleNamespace

import torch

from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Tp:
    def enabled(self, site):
        return False


def _epilogue(*, max_bs=4, stride=4):
    return DsparkVerifyEpilogue(
        max_bs=max_bs, verify_num_draft_tokens=stride, device="cpu", tp_sync=_Tp()
    )


def test_compute_logprobs_matches_the_eager_math():
    epi = _epilogue()
    bs, stride, vocab, k = 3, 4, 97, 5
    rows = bs * stride
    logits = torch.randn((rows, vocab), dtype=torch.float32)
    tokens = torch.randint(0, vocab, (bs, stride), dtype=torch.int64)
    epi.out_tokens_buf[:bs].copy_(tokens)
    epi._logprob_top_k = k

    epi._compute_logprobs(logits, bs)

    ref = torch.log_softmax(logits, dim=-1)
    ref.clamp_(min=torch.finfo(ref.dtype).min)
    ref_lp = ref.gather(1, tokens.reshape(-1, 1)).view(bs, stride)
    ref_val, ref_idx = torch.topk(ref, k)
    assert torch.equal(epi._logprob_buf[:bs], ref_lp)
    assert torch.equal(epi._logprob_top_bufs[k][0][:rows], ref_val)
    assert torch.equal(epi._logprob_top_bufs[k][1][:rows], ref_idx)


def test_publish_requires_a_captured_batch_size_and_matching_top_k():
    epi = _epilogue()
    bs, stride, vocab, k = 2, 4, 31, 3
    epi._logprob_top_k = k
    epi._compute_logprobs(torch.randn((bs * stride, vocab)), bs)
    out = SimpleNamespace(
        next_token_logprobs=None,
        next_token_top_logprobs_val=None,
        next_token_top_logprobs_idx=None,
    )

    # Not captured yet.
    assert epi.publish_logprobs(out, bs, k) is False

    epi._captured_logprob_k[bs] = k
    assert epi.publish_logprobs(out, bs, k) is True
    assert out.next_token_logprobs.shape == (bs, stride)
    assert out.next_token_top_logprobs_val.shape == (bs * stride, k)
    assert out.next_token_top_logprobs_idx.shape == (bs * stride, k)

    # A different top-k or batch size falls back to the eager path.
    assert epi.publish_logprobs(out, bs, k + 1) is False
    assert epi.publish_logprobs(out, bs + 1, k) is False


def test_capture_top_k_is_fixed_at_construction(monkeypatch):
    # The verify graph is captured at startup, so the tail's k cannot come from
    # the step; it is fixed when the epilogue is built.
    monkeypatch.setenv("SGLANG_NPU_DSV41_VERIFY_LOGPROB_GRAPH", "5")
    epi = _epilogue()
    assert epi._logprob_top_k == 5
    epi.begin_static_step(2, True)
    assert epi._logprob_top_k == 5


def test_negative_capture_top_k_disables_the_tail(monkeypatch):
    monkeypatch.setenv("SGLANG_NPU_DSV41_VERIFY_LOGPROB_GRAPH", "-1")
    epi = _epilogue()
    assert epi._logprob_top_k is None
