# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_ascend.attention.utils import PreprocessType
from vllm_ascend.models.glm5next import model as model_module
from vllm_ascend.models.glm5next import mtp as mtp_module

TP_SIZE = 2
HIDDEN_SIZE = 4


class _Norm(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(HIDDEN_SIZE))
        self.variance_epsilon = 1e-6

    def forward(self, x, residual=None):
        if residual is not None:
            x = x + residual
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return normalized if residual is None else (normalized, x)


class _Attention(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.o_proj = SimpleNamespace(reduce_results=True)

    def forward(self, hidden_states, positions):
        assert hidden_states.shape[0] == positions.shape[0]
        self.hidden_states = hidden_states
        # Each TP rank contributes the same partial projection in this mock.
        return hidden_states * (TP_SIZE if self.o_proj.reduce_results else 1)


class _MoE(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.already_sequence_parallel = None

    def forward(self, x, already_sequence_parallel=False):
        self.already_sequence_parallel = already_sequence_parallel
        return x * 0.5


@pytest.mark.parametrize("use_sp", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 3, 4])
@pytest.mark.parametrize("rank", range(TP_SIZE))
def test_mtp_sp_preserves_full_recycled_states(monkeypatch, use_sp, num_tokens, rank):
    monkeypatch.setattr(model_module, "Glm5NextMLAAttention", _Attention)
    monkeypatch.setattr(model_module, "Glm5NextMoE", _MoE)
    monkeypatch.setattr(model_module, "RMSNorm", _Norm)
    config = SimpleNamespace(
        num_hidden_layers=1,
        hidden_size=HIDDEN_SIZE,
        mhc=True,
        n_routed_experts=8,
        rms_norm_eps=1e-6,
        v_head_dim=HIDDEN_SIZE,
        kv_lora_rank=HIDDEN_SIZE,
        num_attention_heads=TP_SIZE,
        qk_nope_head_dim=HIDDEN_SIZE,
        qk_rope_head_dim=HIDDEN_SIZE,
        q_lora_rank=HIDDEN_SIZE,
        max_position_embeddings=128,
        mla_use_nope=False,
        mlp_layer_types=["sparse"],
    )
    runtime = SimpleNamespace(
        cache_config=None,
        quant_config=None,
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=use_sp),
    )
    decoder = model_module.Glm5NextDecoderLayer(runtime, config, 1, is_mtp_layer=True)
    assert decoder.self_attn.o_proj.reduce_results is (not use_sp)

    predictor = mtp_module.Glm5NextMultiTokenPredictorLayer.__new__(mtp_module.Glm5NextMultiTokenPredictorLayer)
    nn.Module.__init__(predictor)
    predictor.enorm = _Norm()
    predictor.hnorm = _Norm()
    predictor.eh_proj = nn.Identity()
    predictor.mtp_block = decoder
    predictor.shared_head = nn.Module()
    predictor.shared_head.norm = _Norm()
    # Isolate the unrelated fused input normalization kernel.
    monkeypatch.setattr(torch.ops.vllm, "glm5next_mtp_eh_norm", lambda p, e, h, *args: e + h)

    collectives: list[str] = []

    def pad(x):
        return torch.nn.functional.pad(x, (0, 0, 0, (-x.shape[0]) % TP_SIZE))

    def shard(x):
        return x.chunk(TP_SIZE, dim=0)[rank]

    def reduce_scatter(x):
        assert collectives[-1] == "ag_attention"
        collectives.append("rs")
        return shard(x * TP_SIZE)

    def all_gather(x):
        if x.shape[-1] == HIDDEN_SIZE:
            collectives.append("ag_attention")
            full_states = norm(combined)
        else:
            assert collectives[-1] == "rs"
            collectives.append("ag_output")
            full_states = torch.cat([normalized * 0.5, residual], dim=-1)
        torch.testing.assert_close(x, shard(pad(full_states)))
        return pad(full_states)

    monkeypatch.setattr(model_module, "pad_sequence_parallel_tokens", pad)
    monkeypatch.setattr(model_module, "sp_shard", shard)
    monkeypatch.setattr(model_module, "sp_reduce_scatter", reduce_scatter)
    monkeypatch.setattr(model_module, "sp_all_gather", all_gather)
    # A second chunk/gather inside MoE would corrupt the rank-local token layout.
    monkeypatch.setattr(model_module, "sequence_parallel_chunk", lambda x: pytest.fail("double sharding"))
    monkeypatch.setattr(model_module, "tensor_model_parallel_all_gather", lambda *args: pytest.fail("early gather"))

    embeds = torch.arange(num_tokens * HIDDEN_SIZE, dtype=torch.float32).view(num_tokens, HIDDEN_SIZE) / 10
    hidden = torch.flip(embeds, dims=[-1])
    original_embeds = embeds.clone()
    norm = _Norm()
    for step in range(3):
        combined = embeds + hidden
        normalized, residual = norm(norm(combined) * TP_SIZE, combined)
        expected, _ = norm(normalized * 0.5, residual)
        logits_hidden, recycled_hidden = predictor(
            torch.arange(num_tokens), torch.arange(num_tokens) + step, hidden, embeds, step
        )
        for output in (logits_hidden, recycled_hidden):
            assert output.shape == (num_tokens, HIDDEN_SIZE)
            torch.testing.assert_close(output, expected)
        assert decoder.mlp.already_sequence_parallel is use_sp
        torch.testing.assert_close(decoder.self_attn.hidden_states, norm(combined))
        hidden = recycled_hidden
    expected_collectives = ["ag_attention", "rs", "ag_output"] * 3 if use_sp else []
    assert collectives == expected_collectives
    torch.testing.assert_close(embeds, original_embeds)


@pytest.mark.parametrize("accepted_index", range(6))
def test_first_draft_selects_dynamic_row_after_attention(monkeypatch, accepted_index):
    num_tokens = 6
    block = model_module.Glm5NextDecoderLayer.__new__(model_module.Glm5NextDecoderLayer)
    nn.Module.__init__(block)
    block.mhc = False
    block.is_mtp_layer = True
    block.is_sequence_parallel = False
    block._mlp_is_moe = True
    block.self_attn = _Attention()
    block.input_layernorm = _Norm()
    block.post_attention_layernorm = _Norm()
    block.mlp = _MoE()
    block.mtp_selected_rows = None
    block.mtp_first_query_len = num_tokens

    predictor = mtp_module.Glm5NextMultiTokenPredictorLayer.__new__(mtp_module.Glm5NextMultiTokenPredictorLayer)
    nn.Module.__init__(predictor)
    predictor.enorm = _Norm()
    predictor.hnorm = _Norm()
    predictor.eh_proj = nn.Identity()
    predictor.mtp_block = block
    predictor.shared_head = nn.Module()
    predictor.shared_head.norm = _Norm()
    monkeypatch.setattr(torch.ops.vllm, "glm5next_mtp_eh_norm", lambda p, e, h, *args: e + h)

    positions = torch.arange(num_tokens)
    hidden = torch.arange(num_tokens * HIDDEN_SIZE, dtype=torch.float32).reshape(num_tokens, HIDDEN_SIZE)
    embeds = torch.zeros_like(hidden)
    baseline, _ = predictor(positions, positions, hidden, embeds)
    expected_attention_input = block.self_attn.hidden_states.clone()
    # The capture-time pointer is reused when the actual accepted position changes.
    slot = torch.zeros(1, dtype=torch.int64)
    block.mtp_selected_rows = slot
    slot.fill_(accepted_index)
    observed = []
    block.mlp.register_forward_pre_hook(lambda _, args: observed.append(args[0].shape[0]))
    optimized, feedback = predictor(positions, positions, hidden, embeds)
    torch.testing.assert_close(block.self_attn.hidden_states, expected_attention_input, rtol=0, atol=0)
    assert observed == [1]
    assert feedback is optimized
    torch.testing.assert_close(optimized[slot], baseline[slot], rtol=0, atol=0)


@pytest.mark.parametrize(
    "main_dtype,index_dtype,oproj_tp,offload,enabled",
    [
        ("fp8", torch.float8_e4m3fn, 1, False, True),
        ("int8", torch.float8_e4m3fn, 1, False, False),
        ("fp8", torch.int8, 1, False, False),
        ("fp8", torch.float8_e4m3fn, 2, False, False),
        ("fp8", torch.float8_e4m3fn, 1, True, False),
    ],
)
def test_capture_selection_requires_packed_fp8_and_native_output(
    monkeypatch, main_dtype, index_dtype, oproj_tp, offload, enabled
):
    cfg = SimpleNamespace(finegrained_tp_config=SimpleNamespace(oproj_tensor_parallel_size=oproj_tp))
    monkeypatch.setattr(mtp_module, "get_ascend_config", lambda: cfg)
    impl = mtp_module.Glm5NextKPoolIndexerBackend.__new__(mtp_module.Glm5NextKPoolIndexerBackend)
    nn.Module.__init__(impl)
    impl.k_cache = SimpleNamespace(dtype=index_dtype)
    impl.topk_indices_buffer = torch.empty((6, 16), dtype=torch.int32)
    sfa = object.__new__(mtp_module.AscendSFAImpl)
    sfa.qk_rope_head_dim = 0
    sfa.kv_cache_dtype = main_dtype
    sfa.store_kv_cache_on_host = offload
    sfa.g_proj = sfa._parallel_o_proj = None
    sfa.indexer = SimpleNamespace(impl=impl)
    sfa.topk_indices_buffer = impl.topk_indices_buffer
    block = SimpleNamespace()
    predictor = SimpleNamespace(
        model=SimpleNamespace(
            num_mtp_layers=1,
            _mtp_layers=[SimpleNamespace(mtp_block=block)],
            _mtp_mla_attns=[SimpleNamespace(mla_attn=SimpleNamespace(impl=sfa))],
        )
    )
    slot = torch.zeros(1, dtype=torch.int64)
    with mtp_module.Glm5NextMTP.capture_single_request_tail(predictor, slot, 6):
        assert block.mtp_selected_rows is slot
        assert (sfa.mtp_query_selection is not None) is enabled
    assert block.mtp_selected_rows is None and block.mtp_first_query_len == 0
    assert sfa.mtp_query_selection is None


@pytest.mark.parametrize(
    "skip,owns_cache,capturing,expected",
    [
        (True, False, True, ("draft.keys", "draft.tail")),
        (False, False, True, ()),
        (True, True, True, ()),
        (True, False, False, ()),
    ],
)
def test_reused_draft_metadata_requires_an_inactive_indexer(skip, owns_cache, capturing, expected):
    attention = object.__new__(mtp_module.AscendSFAImpl)
    attention._skip_topk = skip
    attention.has_indexer = True
    attention.skip_indexer_pre_process = not owns_cache
    attention.mtp_query_selection = (torch.zeros(1), 6) if capturing else None
    attention.preprocess_type = PreprocessType.NATIVE
    attention.layerwise_kv_cache_hook = None
    attention.vllm_config = SimpleNamespace(kv_transfer_config=None)
    attention.indexer = SimpleNamespace(
        impl=SimpleNamespace(
            k_cache=SimpleNamespace(prefix="draft.keys"),
            tail_cache=SimpleNamespace(prefix="draft.tail"),
        )
    )
    model = SimpleNamespace(
        num_mtp_layers=1, _mtp_mla_attns=[SimpleNamespace(mla_attn=SimpleNamespace(impl=attention))]
    )
    assert mtp_module.Glm5NextMTP.unused_cache_layers_for_draft_decode_capture(SimpleNamespace(model=model)) == expected


@pytest.mark.parametrize("selected,previous", [(False, False), (True, False), (True, True)])
def test_selected_prefill_restores_compile_mode_on_exception(selected, previous):
    from vllm_ascend.models.glm5next import mtp as mtp_module

    slot = torch.zeros(1, dtype=torch.long) if selected else None
    predictor = SimpleNamespace(
        do_not_compile=previous,
        model=SimpleNamespace(_mtp_layers=[SimpleNamespace(mtp_block=SimpleNamespace(mtp_selected_rows=slot))]),
    )
    with (
        pytest.raises(RuntimeError, match="capture failed"),
        mtp_module.Glm5NextMTP.capture_selected_mtp_prefill_forward(predictor),
    ):
        assert predictor.do_not_compile is (selected or previous)
        raise RuntimeError("capture failed")
    assert predictor.do_not_compile is previous
