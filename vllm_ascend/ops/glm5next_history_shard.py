# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 GLM draft indexer with TP-striped logical index pages."""

import torch

from vllm_ascend.ops.triton.glm5next_history_shard import local_page_inputs, merge_candidates, pack_candidates


def sharded_pool_key_indexer(
    query, cache, weights, pool_tail, *, block_table, topk, pool_size, scoring, indexer_op, group, **layout
):
    rows = query.shape[0]
    page_size = cache.shape[1]
    world, rank = group.world_size, group.rank_in_group
    visible, count, tables, lengths, ends = local_page_inputs(
        scoring.positions[:rows], scoring.cum_query_lens[-1], block_table, pool_size, page_size, world, rank
    )
    padded_query = torch.cat((query, torch.zeros_like(query[:1])))
    padded_weights = torch.cat((weights, torch.zeros_like(weights[:1])))
    indices, scores = indexer_op(
        padded_query,
        cache,
        padded_weights,
        torch.zeros_like(lengths),
        actual_seq_q=ends,
        actual_seq_k=lengths,
        block_table=tables,
        layout_q="TND",
        layout_k="PA_BBND",
        topk=topk,
        pool_size=pool_size,
        mask_mode=0,
        return_value=True,
    )
    local = pack_candidates(indices, scores, count, pool_size, page_size, world, rank)
    gathered = torch.empty((world * rows, *local.shape[1:]), device=query.device, dtype=local.dtype)
    torch.distributed.all_gather_into_tensor(gathered, local, group=group.device_group)
    return merge_candidates(gathered.view(world, *local.shape), visible, pool_size), None
