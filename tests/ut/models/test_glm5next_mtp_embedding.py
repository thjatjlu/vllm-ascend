# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""MTP must load a local embedding when the target's PP stage has none."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.models.glm5next import model as glm_model
from vllm_ascend.models.glm5next import mtp as mtp_module
from vllm_ascend.ops.vocab_parallel_embedding import AscendVocabParallelEmbedding


def _draft_pp_context(pp_size):
    # vLLM main gates on in_single_pp_stage(); v0.34.0 reads the PP group size.
    if hasattr(eagle_utils, "in_single_pp_stage"):
        return patch.object(eagle_utils, "in_single_pp_stage", return_value=pp_size > 1)
    return patch.object(eagle_utils, "get_pp_group", return_value=SimpleNamespace(world_size=pp_size))


@pytest.fixture
def mtp():
    model = mtp_module.Glm5NextMTP.__new__(mtp_module.Glm5NextMTP)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=45, num_nextn_predict_layers=1, n_routed_experts=0)
    model.is_rot_weight_used = False
    model.model = nn.Module()
    model.model.mtp_start_layer_idx = 45
    model.model.num_mtp_layers = 1
    model.model.embed_tokens = nn.Embedding(8, 4)
    model.model.embed_tokens.weight.data.fill_(float("nan"))
    layer = nn.Module()
    layer.enorm = nn.LayerNorm(4, bias=False)
    model.model.layers = nn.ModuleDict({"45": layer})
    with patch.object(mtp_module, "fused_moe_make_expert_params_mapping", return_value=[]):
        yield model


def _mtp_weight():
    return "model.layers.45.enorm.weight", torch.ones(4)


@pytest.mark.parametrize("prefix", ["model.", "model.language_model."])
def test_loads_checkpoint_embedding_on_last_pp_stage(mtp, prefix):
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    loaded = mtp.load_weights([(prefix + "embed_tokens.weight", embedding), _mtp_weight()])
    assert "model.embed_tokens.weight" in loaded
    assert mtp.has_own_embed_tokens
    torch.testing.assert_close(mtp.model.embed_tokens.weight, embedding)
    local_embedding = mtp.model.embed_tokens
    target = SimpleNamespace(embed_tokens=PPMissingLayer())
    with _draft_pp_context(2):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)
    assert mtp.model.embed_tokens is local_embedding


def test_no_pp_reuses_equal_target_embedding(mtp):
    embedding = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    mtp.load_weights([("model.embed_tokens.weight", embedding), _mtp_weight()])
    target = SimpleNamespace(embed_tokens=nn.Embedding.from_pretrained(embedding))
    with _draft_pp_context(1):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)
    assert mtp.model.embed_tokens is target.embed_tokens


def test_missing_checkpoint_embedding_is_rejected_without_target_copy(mtp):
    mtp.load_weights([_mtp_weight()])
    assert not mtp.has_own_embed_tokens
    target = SimpleNamespace(embed_tokens=PPMissingLayer())
    with (
        _draft_pp_context(2),
        pytest.raises(RuntimeError, match="needs the target input embedding"),
    ):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)


@pytest.mark.parametrize("shared_first", [False, True])
def test_mtp_specific_embedding_takes_precedence(mtp, shared_first):
    shared = "model.embed_tokens.weight", torch.ones(8, 4)
    own = "model.layers.45.embed_tokens.weight", torch.full((8, 4), 2.0)
    weights = [shared, own] if shared_first else [own, shared]
    mtp.load_weights([*weights, _mtp_weight()])
    torch.testing.assert_close(mtp.model.embed_tokens.weight, own[1])
    assert mtp.has_own_embed_tokens


def test_embedding_does_not_hide_missing_mtp_layer(mtp):
    with pytest.raises(ValueError, match="layer 45 weights missing"):
        mtp.load_weights([("model.embed_tokens.weight", torch.ones(8, 4))])


def test_full_draft_embedding_retained_with_sharded_target(mtp):
    tables = torch.arange(96, dtype=torch.bfloat16).reshape(24, 4)
    draft = AscendVocabParallelEmbedding(24, 4, params_dtype=tables.dtype, padding_size=8, disable_tp=True)
    mtp.model.embed_tokens = draft
    mtp.load_weights([("model.language_model.embed_tokens.weight", tables), _mtp_weight()])
    # Reuse the real upstream model-loading path: equal full/shard values on
    # the overlapping vocabulary must not make this a shared target table.
    target = SimpleNamespace(embed_tokens=nn.Embedding.from_pretrained(tables[:3].clone()))
    with _draft_pp_context(1):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, target)
    assert mtp.model.embed_tokens is draft
    assert draft.weight.shape == tables.shape
    assert draft.output_reduce_group is None
    token_ids = torch.tensor([0, 2, 3, 11, 22, 23])
    torch.testing.assert_close(draft._forward_standard(token_ids), tables[token_ids], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("setting", "value", "expected"),
    [
        ("defaults", None, True),
        ("ascend.low_latency_tp", False, False),
        ("fine.embedding_tensor_parallel_size", 2, False),
        ("parallel.tensor_parallel_size", 4, False),
        ("parallel.data_parallel_size", 2, False),
        ("parallel.pipeline_parallel_size", 2, False),
        ("parallel.prefill_context_parallel_size", 2, False),
        ("parallel.decode_context_parallel_size", 2, False),
        ("parallel.enable_expert_parallel", True, False),
        ("scheduler.max_num_seqs", 2, False),
        ("speculative.num_speculative_tokens", 3, False),
        ("speculative.method", "eagle", False),
        ("runtime.lora_config", object(), False),
        ("soc", False, False),
    ],
)
def test_target_embedding_replication_scope(setting, value, expected):
    parallel = SimpleNamespace(
        tensor_parallel_size=8,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=False,
    )
    speculative = SimpleNamespace(method="mtp", num_speculative_tokens=5)
    scheduler = SimpleNamespace(max_num_seqs=1)
    fine = SimpleNamespace(embedding_tensor_parallel_size=0)
    ascend = SimpleNamespace(low_latency_tp=True, finegrained_tp_config=fine)
    runtime = SimpleNamespace(
        parallel_config=parallel, scheduler_config=scheduler, speculative_config=speculative, lora_config=None
    )
    grouped = dict(
        parallel=parallel, speculative=speculative, scheduler=scheduler, fine=fine, ascend=ascend, runtime=runtime
    )
    if "." in setting:
        tree, key = setting.split(".")
        setattr(grouped[tree], key, value)
    with (
        patch.object(glm_model, "get_ascend_config", return_value=ascend),
        patch.object(glm_model, "is_950", return_value=setting != "soc"),
    ):
        assert glm_model._replicate_target_token_embedding(runtime) is expected


def test_full_target_and_draft_share_storage_and_preserve_all_shards(mtp):
    weights = torch.arange(24 * 4, dtype=torch.bfloat16).reshape(24, 4)
    target_table = AscendVocabParallelEmbedding(24, 4, params_dtype=weights.dtype, padding_size=8, disable_tp=True)
    draft_table = AscendVocabParallelEmbedding(24, 4, params_dtype=weights.dtype, padding_size=8, disable_tp=True)
    with torch.no_grad():
        target_table.weight.copy_(weights)
    mtp.model.embed_tokens = draft_table
    mtp.load_weights([("model.language_model.embed_tokens.weight", weights), _mtp_weight()])
    with _draft_pp_context(1):
        eagle_utils.maybe_share_target_embed(mtp, mtp.model, SimpleNamespace(embed_tokens=target_table))
    assert mtp.model.embed_tokens is target_table
    assert mtp.model.embed_tokens.weight.data_ptr() == target_table.weight.data_ptr()
    assert target_table.tp_size == 1 and target_table.output_reduce_group is None
    # Every emulated TP shard boundary, and a graph-shaped Q6 embedding lookup.
    ids = torch.arange(24)
    reference = sum(torch.where(((ids >= i * 3) & (ids < (i + 1) * 3)).unsqueeze(1), weights[ids], 0) for i in range(8))
    for row in ids.reshape(-1, 6):
        actual = target_table._forward_standard(row)
        assert torch.equal(actual.view(torch.int16), reference[row].view(torch.int16))
