# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host metadata for a fixed, single-request GLM5-Next MTP verification step."""

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger

from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolMetadataBuilder, AscendIndexerKPoolTailMetadataBuilder
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.models.glm5next.kda import Glm5NextGDNHostMetadataBuilder


class GlmSingleVerifyPlan:
    def __init__(self, state):
        self.width = state.vllm_config.num_speculative_tokens + 1
        self.query_cpu = torch.tensor([0, self.width], dtype=torch.int32)
        self.is_prefilling = torch.tensor([False])
        self.attn_groups = None
        self.groups = None

    def _resolve(self, attn_groups):
        groups = []
        for group_id, bucket in enumerate(attn_groups):
            group_entries = []
            for group in bucket:
                builder = group.get_metadata_builder(0)
                if callable(getattr(builder, "prepare_step_metadata", None)) or getattr(
                    group.backend, "uses_qsa_page_major_kv_view", False
                ):
                    return None
                kda = type(builder) is Glm5NextGDNHostMetadataBuilder
                if kda:
                    builder._ensure_conv_index_buffers()
                    if (
                        builder._spec_conv_indices is None
                        or builder.vllm_config.cache_config.mamba_cache_mode != "align"
                        or builder.kv_cache_spec.num_speculative_blocks < builder.num_spec
                    ):
                        return None
                elif not isinstance(
                    builder,
                    (
                        AscendSFAMetadataBuilder,
                        AscendIndexerKPoolMetadataBuilder,
                        AscendIndexerKPoolTailMetadataBuilder,
                    ),
                ):
                    return None
                group_entries.append((group, kda))
            if group_entries:
                groups.append((group_id, group_entries))
        if not any(kda for _, entries in groups for _, kda in entries):
            return None
        logger.info_once(
            "Using single-request GLM verification metadata with %s groups",
            tuple(tuple(type(g.get_metadata_builder(0)).__name__ for g, _ in entries) for _, entries in groups),
        )
        return groups

    def build(self, state, batch, mode, tables, slots, attn_groups, for_capture, pcp):
        if (
            mode != CUDAGraphMode.FULL
            or for_capture
            or pcp is not None
            or batch.is_dummy
            or not batch.decode_graph_eligible
            or batch.has_prefill
            or batch.num_reqs != 1
            or batch.num_reqs_after_padding != 1
            or batch.is_prefilling_np[0]
            or batch.num_tokens != self.width
            or batch.num_tokens_after_padding != self.width
            or batch.num_draft_tokens != self.width - 1
            or getattr(batch, "max_query_len", None) not in (None, self.width)
            or getattr(state, "recoverssm", None) is not None
            or batch.query_start_loc_np[0] != 0
            or batch.query_start_loc_np[1] != self.width
            or getattr(batch, "mamba_prefill_checkpoints", None)
        ):
            return None
        if attn_groups is not self.attn_groups:
            self.groups = self._resolve(attn_groups)
            self.attn_groups = attn_groups
        if self.groups is None:
            return None
        # idx_mapping_np and idx_mapping encode the same current request slot.
        # The compute stream reads the corrected accepted count before the next
        # postprocess mutates it. Each GDN group writes its own captured output.
        index = int(batch.idx_mapping_np[0])
        accepted = state.num_accepted_tokens_gpu[index : index + 1]
        seq_cpu = torch.from_numpy(batch.seq_lens_np)[:1]
        seq = batch.seq_lens[:1]
        metadata = {}
        for group_id, entries in self.groups:
            common = AscendCommonAttentionMetadata(
                query_start_loc=batch.query_start_loc,
                query_start_loc_cpu=self.query_cpu,
                seq_lens=seq,
                seq_lens_cpu=seq_cpu,
                seq_lens_cpu_upper_bound=seq_cpu,
                num_reqs=1,
                num_actual_tokens=self.width,
                num_input_tokens=self.width,
                max_query_len=self.width,
                max_seq_len=state.max_model_len,
                positions=batch.positions,
                block_table_tensor=tables[group_id],
                slot_mapping=slots[group_id],
                attn_state=batch.attn_state,
                is_prefilling=self.is_prefilling,
                causal=True,
            )
            for group, kda in entries:
                if kda:
                    # The fused GDN preparation reads the current block table
                    # and sequence length directly. Its output does not use the
                    # runner's separately materialized aligned-state matrix.
                    obj = group.get_metadata_builder(0)._build_fixed_verify(
                        group._with_kernel_block_table(common), accepted
                    )
                    assert obj is not None
                else:
                    obj = group.build_metadata(common)
                metadata.update(dict.fromkeys(group.layer_names, obj))
        return metadata
