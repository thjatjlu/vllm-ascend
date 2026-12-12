# SPDX-License-Identifier: Apache-2.0
"""Split one GLM draft query into disjoint sparse-key tiles on A5."""

import torch
from vllm.logger import logger
from vllm.triton_utils import tl, triton

PARTS = 17
WIDTH = 128
HEADS = 8
HEAD_DIM = 512


@triton.jit
def _merge(
    out,
    maxima,
    sums,
    ids,
    seq_len,
    dst,
    PARTS: tl.constexpr,
    WIDTH: tl.constexpr,
    P: tl.constexpr,
    CHANNEL: tl.constexpr,
):
    head = tl.program_id(0)
    channels = tl.program_id(1) * CHANNEL + tl.arange(0, CHANNEL)
    parts = tl.arange(0, P)
    # Ignore padding and indices beyond the actual KV length for every tile.
    columns = tl.arange(0, WIDTH)
    indices = tl.load(ids + parts[:, None] * WIDTH + columns[None, :], parts[:, None] < PARTS, -1)
    valid = (indices >= 0) & (indices < tl.load(seq_len))
    has_rows = tl.max(valid.to(tl.int32), axis=1) != 0
    maximum = tl.load(maxima + parts * 8 + head, has_rows, -float("inf"))
    mass = tl.load(sums + parts * 8 + head, has_rows, 0.0)
    live = has_rows & (mass > 0)
    row_maximum = tl.max(tl.where(live, maximum, -float("inf")), axis=0)
    weight = tl.where(live, mass * tl.exp(maximum - row_maximum), 0.0)
    normalizer = tl.sum(weight, axis=0)
    partial = tl.load(out + (parts[:, None] * 8 + head) * 512 + channels[None, :], live[:, None], 0.0).to(tl.float32)
    merged = tl.sum(partial * weight[:, None], axis=0) / tl.where(normalizer > 0, normalizer, 1.0)
    tl.store(dst + head * 512 + channels, merged.to(tl.bfloat16))


def split_q1_sfa(q, kv, ids, table, q_end, key_end, scale):
    logger.info_once("GLM MTP Q1 entered split_q1_sfa (17 sparse-key tiles of 128, FP8 KV, BF16 query)")
    out = torch.empty_like(q)
    # Each tile uses the same query and the selected indices' original visibility.
    compact = ids.view(PARTS, 1, WIDTH)
    repeated = q.expand(PARTS, -1, -1).contiguous()
    local, maxima, sums = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
        query=repeated,
        key=kv,
        value=kv,
        sparse_indices=compact,
        scale_value=scale,
        block_table=table,
        actual_seq_lengths_query=q_end,
        actual_seq_lengths_kv=key_end,
        key_quant_mode=2,
        value_quant_mode=2,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=0,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=0,
        return_softmax_lse=True,
    )
    assert local.shape == (PARTS, HEADS, HEAD_DIM) and maxima.shape == sums.shape == (1, PARTS, HEADS)
    assert local.is_contiguous() and maxima.is_contiguous() and sums.is_contiguous()
    _merge[(HEADS, 8)](local, maxima, sums, compact, key_end, out, PARTS, WIDTH, triton.next_power_of_2(PARTS), 64)
    return out
