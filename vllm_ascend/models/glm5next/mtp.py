# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import typing
from collections.abc import Callable, Iterable
from contextlib import contextmanager

import torch
import torch.nn as nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.deepseek_mtp import SharedHead
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MixtureOfExperts
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.linearnorm.fused_eh_norm import fused_eh_norm
from vllm_ascend.utils import is_rot_weight_used

from .model import (
    Glm5NextDecoderLayer,
    Glm5NextMLAAttention,
    Glm5NextMoE,
    _try_load_fp8_indexer_wk,
    get_spec_layer_idx_from_weight_name,
)


def glm5next_mtp_eh_norm(
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    # Keep the Triton launch opaque to Dynamo. The current Ascend generated-code
    # cache can retain process-local kernel_side_table indices for directly
    # captured launches, which cannot be replayed in a fresh process.
    return fused_eh_norm(positions, inputs_embeds, previous_hidden, enorm_weight, hnorm_weight, eps)


def glm5next_mtp_eh_norm_fake(
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return inputs_embeds.new_empty((inputs_embeds.shape[0], 2 * inputs_embeds.shape[1]))


direct_register_custom_op(
    op_name="glm5next_mtp_eh_norm",
    op_func=glm5next_mtp_eh_norm,
    mutates_args=[],
    fake_impl=glm5next_mtp_eh_norm_fake,
)


class Glm5NextMultiTokenPredictorLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_text_config
        self.config = config
        quant_config = vllm_config.quant_config

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)

        # Reserve room for the incomplete pool tail and align the sparse MLA
        # buffer width to BLOCK_N=128.
        topk_tokens = config.index_topk
        assert topk_tokens is not None
        kpool = config.index_kpool
        assert kpool is not None
        buffer_width = topk_tokens + (kpool - 1 if kpool > 1 else 0)
        sparse_topk_block_n = 128
        buffer_width = ((buffer_width + sparse_topk_block_n - 1) // sparse_topk_block_n) * sparse_topk_block_n
        topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            buffer_width,
            dtype=torch.int32,
            device=current_platform.device_type,
        )
        self.shared_head = SharedHead(config=config, prefix=prefix, quant_config=quant_config)
        # MTP layers sit past the base model's hidden layers; parse the index
        # from the prefix (e.g. "...layers.32") so the decoder builds an MLA
        # (DSA) layer rather than KDA for the MTP path.
        layer_idx = int(prefix.rsplit(".", 1)[-1])
        self.mtp_block = Glm5NextDecoderLayer(
            vllm_config=vllm_config,
            config=config,
            layer_idx=layer_idx,
            prefix=prefix,
            topk_indices_buffer=topk_indices_buffer,
            is_mtp_layer=True,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_index: int = 0,
    ) -> torch.Tensor:
        assert inputs_embeds is not None
        # Fused: zero pos-0 embeds + enorm(embeds) + hnorm(prev) + cat -> [N, 2H].
        eh_input = torch.ops.vllm.glm5next_mtp_eh_norm(
            positions,
            inputs_embeds,
            previous_hidden_states,
            self.enorm.weight,
            self.hnorm.weight,
            self.enorm.variance_epsilon,
        )
        hidden_states = self.eh_proj(eh_input)
        # Fuse the residual add and final RMSNorm. Glm5NextMoE already performs
        # its all-reduce, so no collective is needed here. The post-norm result
        # feeds both draft logits and the next recycled hidden state.
        hidden_states, residual, _, _ = self.mtp_block(positions=positions, hidden_states=hidden_states, residual=None)
        if (
            getattr(self.mtp_block, "mtp_selected_rows", None) is not None
            and positions.shape[0] == self.mtp_block.mtp_first_query_len
            and not torch.compiler.is_compiling()
        ):
            assert hidden_states.shape[0] == residual.shape[0] == 1
            logger.info_once(
                "Captured GLM MTP selected FFN with actual input rows=%d and output rows=%d (first query=%d).",
                residual.shape[0],
                hidden_states.shape[0],
                positions.shape[0],
            )
        hidden_states, _ = self.shared_head.norm(hidden_states, residual=residual)
        if hidden_states.shape[0] == 1 and positions.shape[0] > 1:
            # The first-draft API reads only the selected row for logits and
            # feedback. Keep its original Q-row index contract as a view.
            hidden_states = hidden_states.expand(positions.shape[0], -1)
        return hidden_states, hidden_states


class Glm5NextMultiTokenPredictor(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers
        self.layers = torch.nn.ModuleDict(
            {
                str(idx): Glm5NextMultiTokenPredictorLayer(vllm_config, f"{prefix}.layers.{idx}")
                for idx in range(
                    self.mtp_start_layer_idx,
                    self.mtp_start_layer_idx + self.num_mtp_layers,
                )
            }
        )
        # A single-request TP draft can trade one embedding table per rank for
        # removing its mask and all-reduce on every autoregressive draft step.
        ascend_config = get_ascend_config()
        parallel = vllm_config.parallel_config
        replicate_embedding = (
            ascend_config.low_latency_tp
            and vllm_config.scheduler_config.max_num_seqs == 1
            and parallel.tensor_parallel_size > 1
            and parallel.data_parallel_size == parallel.pipeline_parallel_size == 1
            and parallel.decode_context_parallel_size == parallel.prefill_context_parallel_size == 1
            and not parallel.enable_expert_parallel
            and ascend_config.finegrained_tp_config.embedding_tensor_parallel_size <= 1
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
            disable_tp=replicate_embedding,
        )
        # Plain list for the per-propose lookup: ModuleDict[str(...)] builds a
        # string and hashes it on every draft step.
        self._mtp_layers = list(self.layers.values())
        self._mtp_mla_attns = []
        for layer in self._mtp_layers:
            self_attn = layer.mtp_block.self_attn
            assert isinstance(self_attn, Glm5NextMLAAttention)
            self._mtp_mla_attns.append(self_attn.mla_attn)
            if (
                replicate_embedding
                and parallel.tensor_parallel_size == 8
                and is_950()
                and vllm_config.speculative_config is not None
                and vllm_config.speculative_config.num_speculative_tokens == 5
            ):
                # Kept alive across ACL graph replays. The decoder toggles skip_topk
                # only for the four single-query drafts that reuse the first draft's indices.
                impl = self_attn.mla_attn.mla_attn.impl
                impl.glm_mtp_split_query_ends = torch.tensor(
                    [17], dtype=torch.int32, device=current_platform.device_type
                )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def set_skip_topk(self, skip: bool):
        # index_share_for_mtp_iteration: step 0 computes top-k, steps 1+ reuse.
        for mla_attn in self._mtp_mla_attns:
            mla_attn.skip_topk = skip

    def compact_topk_indices(self, slot_ids: torch.Tensor):
        """Gather the top-k index rows at ``slot_ids`` to the front of the buffer."""
        num_slots = slot_ids.numel()
        for mla_attn in self._mtp_mla_attns:
            topk_indices_buffer = mla_attn.topk_indices_buffer
            assert topk_indices_buffer is not None
            topk_indices_buffer[:num_slots] = topk_indices_buffer[slot_ids]

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        current_step_idx = spec_step_idx % self.num_mtp_layers
        return self._mtp_layers[current_step_idx](
            input_ids,
            positions,
            previous_hidden_states,
            inputs_embeds,
            current_step_idx,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self._mtp_layers[current_step_idx]
        # hidden_states is already post-final-norm (produced in the layer
        # forward and recycled as-is); apply the LM head only, without a
        # second RMSNorm.
        return self.logits_processor(mtp_layer.shared_head.head, hidden_states)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self._mtp_layers[current_step_idx]
        # Vocab-parallel argmax for the greedy draft: per-rank head projection
        # + local argmax + a [batch, 2*tp] (value, index) reduce, instead of
        # materializing and all-gathering full [N, vocab] logits per draft
        # step. Tie-breaking matches the full argmax (shards are contiguous
        # and rank-ordered, so the lowest-rank winner is the lowest global
        # index), so greedy draft tokens are unchanged.
        return self.logits_processor.get_top_tokens(mtp_layer.shared_head.head, hidden_states)


@support_torch_compile
class Glm5NextMTP(nn.Module, DeepseekV2MixtureOfExperts):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = vllm_config.model_config.hf_text_config
        self.quant_config = vllm_config.quant_config
        self.model = Glm5NextMultiTokenPredictor(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self.is_rot_weight_used = is_rot_weight_used(vllm_config)
        if self.is_rot_weight_used:
            self.rot = nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False)
        self.set_moe_parameters()

    @contextmanager
    def capture_single_request_tail(self, indices: torch.Tensor, first_query_len: int):
        # Only the real first-draft model has a single terminal decoder block.
        # Captured index_select reads this same slot on every graph replay.
        if self.model.num_mtp_layers != 1:
            yield
            return
        block = self.model._mtp_layers[0].mtp_block
        sfa = self.model._mtp_mla_attns[0].mla_attn.impl
        # Use only the native TP NoPE/packed-FP8 kernel and its own shared
        # index buffer. Other attention implementations keep their normal Q6.
        select_query = (
            type(sfa) is AscendSFAImpl
            and sfa.qk_rope_head_dim == 0
            and sfa.kv_cache_dtype == "fp8"
            and not sfa.store_kv_cache_on_host
            and get_ascend_config().finegrained_tp_config.oproj_tensor_parallel_size <= 1
            and sfa.g_proj is None
            and sfa._parallel_o_proj is None
            and isinstance(getattr(sfa.indexer, "impl", None), Glm5NextKPoolIndexerBackend)
            and sfa.indexer.impl.enable_sparse_li_c8
            and sfa.topk_indices_buffer is not None
            and sfa.topk_indices_buffer is sfa.indexer.impl.topk_indices_buffer
        )
        logger.info_once(
            "Capturing single-request GLM MTP first graph with selected-row FFN and selected-row PKI/SFA=%s.",
            select_query,
        )
        block.mtp_selected_rows = indices
        block.mtp_first_query_len = first_query_len
        if select_query:
            sfa.mtp_query_selection = (indices, first_query_len)
        try:
            yield
        finally:
            block.mtp_selected_rows = None
            block.mtp_first_query_len = 0
            if select_query:
                sfa.mtp_query_selection = None

    @contextmanager
    def capture_selected_mtp_prefill_forward(self):
        # The initial dummy forward can compile the generic six-row FFN before
        # last_token_indices is available. Record the row-specific Python
        # forward into the first ACL graph; the later graph keeps its compiled
        # callable. The captured graph is still replayed as a single unit.
        layers = self.model._mtp_layers
        if len(layers) != 1 or layers[0].mtp_block.mtp_selected_rows is None:
            yield
            return
        previous = self.do_not_compile
        logger.info_once(
            "Capturing GLM MTP selected FFN through model.forward, model=%s previous_do_not_compile=%s aot=%s.",
            type(self).__name__,
            previous,
            getattr(self, "aot_compiled_fn", None) is not None,
        )
        self.do_not_compile = True
        try:
            yield
        finally:
            self.do_not_compile = previous

    def unused_cache_layers_for_draft_decode_capture(self) -> tuple[str, ...]:
        # Only the B1 selected FP8 path captures this state. A draft which
        # still maintains its own KPool cache needs both metadata builders.
        if self.model.num_mtp_layers != 1:
            return ()
        sfa = self.model._mtp_mla_attns[0].mla_attn.impl
        if type(sfa) is not AscendSFAImpl or not sfa.can_reuse_glm_mtp_decode_metadata():
            return ()
        indexer = sfa.indexer.impl
        return indexer.k_cache.prefix, indexer.tail_cache.prefix

    def set_moe_parameters(self):
        self.num_moe_layers = self.config.num_nextn_predict_layers
        self.num_expert_groups = self.config.n_group
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in self.model.layers.values():
            mlp = layer.mtp_block.mlp
            if isinstance(mlp, Glm5NextMoE):
                example_moe = mlp
                self.moe_mlp_layers.append(mlp)
                self.moe_layers.append(mlp.experts)
        self.extract_moe_parameters(example_moe)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        # Apply the checkpoint-exported correction before MTP's hnorm,
        # matching the quantized AscendDeepSeekMTP input path.
        if self.is_rot_weight_used:
            hidden_states = self.rot(hidden_states)
        return self.model(input_ids, positions, hidden_states, inputs_embeds, spec_step_idx)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.model.compute_logits(hidden_states, spec_step_idx)

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        # Greedy-draft path used when use_local_argmax_reduction is enabled:
        # vocab-parallel argmax, no full-vocab logits.
        return self.model.get_top_tokens(hidden_states, spec_step_idx)

    def _rewrite_spec_layer_name(self, spec_layer: int, name: str) -> str:
        spec_layer_weight_names = [
            "embed_tokens",
            "enorm",
            "hnorm",
            "eh_proj",
            "shared_head",
        ]
        shared_weight_names = ["embed_tokens"]
        spec_layer_weight = False
        shared_weight = False
        for weight_name in spec_layer_weight_names:
            if weight_name in name:
                spec_layer_weight = True
                if weight_name in shared_weight_names:
                    shared_weight = True
                break
        if not spec_layer_weight:
            name = name.replace(f"model.layers.{spec_layer}.", f"model.layers.{spec_layer}.mtp_block.")
        elif shared_weight:
            name = name.replace(f"model.layers.{spec_layer}.", "model.")
        return name

    def _maybe_set_own_lm_head(self, loaded_weights: set[str]) -> None:
        """Record whether the checkpoint shipped an MTP head.

        Glm5NextMultiTokenPredictorLayer always constructs ``shared_head``, so
        module existence does not prove head ownership. GLM-5.3-Flash ships no
        MTP head, leaving ``shared_head.head`` at its allocation-time contents;
        recording that lets the proposer share the target ``lm_head`` instead of
        deciding from those values.
        """
        own_head_weight = f"model.layers.{self.model.mtp_start_layer_idx}.shared_head.head.weight"
        self.has_own_lm_head = own_head_weight in loaded_weights

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if (quant_config := getattr(self, "quant_config", None)) is not None:
            weights = quant_config.get_cache_scale_mapper().apply(weights)

        stacked_params_mapping = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            ("fused_qkv_a_proj", "q_a_proj", 0),
            ("fused_qkv_a_proj", "kv_a_proj_with_mqa", 1),
            ("wk_weights_proj", "wk", 0),
            ("wk_weights_proj", "weights_proj", 1),
        ]
        # ``__init__`` -> ``set_moe_parameters`` -> ``extract_moe_parameters``
        # sets this for real deployments. Modules built without ``__init__``
        # (weight-loading tests, PP-missing-layer stubs) simply have no
        # redundant slots.
        num_redundant_experts = getattr(self, "num_redundant_experts", 0)
        expert_params_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=num_redundant_experts,
        )

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        # Reordering loaders can split an FP8 indexer wk weight/scale pair
        # across load_weights() calls; keep the pending buffer on the model.
        _pending_wk_fp8 = getattr(self, "_pending_indexer_wk_fp8", {})
        self._pending_indexer_wk_fp8 = _pending_wk_fp8
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            # This is an MTP input transform, not a decoder-layer weight.
            # Handle it before filtering out weights outside the MTP layers.
            if name == "rot.weight":
                if self.is_rot_weight_used:
                    default_weight_loader(self.rot.weight, loaded_weight)
                    loaded_params.add(name)
                continue
            # Multimodal (Glm5NextForConditionalGeneration) checkpoints prefix
            # the text-tower weights with "model.language_model."; the MTP head
            # is built as a text-only model (model.layers.*), so strip the
            # prefix to match.
            if name.startswith("model.language_model."):
                name = name.replace("model.language_model.", "model.", 1)
            # The target embedding is absent on the last PP stage. Load a
            # local copy before filtering for MTP layers, while allowing an
            # MTP-specific embedding to take precedence in either file order.
            if name == "model.embed_tokens.weight":
                if name not in loaded_params:
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                continue
            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is None:
                continue
            name = self._rewrite_spec_layer_name(spec_layer, name)

            if _try_load_fp8_indexer_wk(
                name,
                loaded_weight,
                _pending_wk_fp8,
                params_dict,
                loaded_params,
            ):
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                if (param_name == "fused_qkv_a_proj") and name_mapped not in params_dict:
                    continue
                else:
                    name = name_mapped
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping  # type: ignore[assignment]
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)
                    param = params_dict[name_mapped]
                    weight_loader = typing.cast(Callable[..., bool], param.weight_loader)
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        name = name_mapped
                        break
                else:
                    if is_expert_weight:
                        continue
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    name = maybe_remap_kv_scale_name(name, params_dict)  # type: ignore[assignment]
                    if name is None:
                        continue
                    if spec_layer != self.model.mtp_start_layer_idx and ".layers" not in name:
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)

        loaded_layers: set[int] = set()
        for param_name in loaded_params:
            spec_layer = get_spec_layer_idx_from_weight_name(self.config, param_name)
            if spec_layer is not None:
                loaded_layers.add(spec_layer)
        for layer_idx in range(
            self.model.mtp_start_layer_idx,
            self.model.mtp_start_layer_idx + self.model.num_mtp_layers,
        ):
            if layer_idx not in loaded_layers:
                raise ValueError(f"MTP speculative decoding layer {layer_idx} weights missing from checkpoint.")
        if self.is_rot_weight_used and "rot.weight" not in loaded_params:
            raise ValueError("GLM5-Next MTP requires rot.weight when the quantization config sets is_rot_used.")
        self.has_own_embed_tokens = "model.embed_tokens.weight" in loaded_params
        self._maybe_set_own_lm_head(loaded_params)
        return loaded_params
