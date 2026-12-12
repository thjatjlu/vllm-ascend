# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
# AscendMTPSpeculator layers the shared Ascend draft loop
# (AscendTargetDependentARSpeculator) on upstream MTPSpeculator. All MLA-specific
# handling lives in the base, gated by is_mla.
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class AscendMTPSpeculator(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Ascend MTP speculator (MLA draft). All MLA handling is in the base
    (AscendTargetDependentARSpeculator)"""

    def capture(self) -> None:
        if self.max_num_reqs != 1:
            return super().capture()
        enable = getattr(getattr(self, "model", None), "capture_single_request_tail", None)
        if enable is None:
            return super().capture()
        parallel = self.vllm_config.parallel_config
        if (
            self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            or not get_ascend_config().low_latency_tp
            or parallel.tensor_parallel_size <= 1
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.enable_expert_parallel
            or parallel.enable_eplb
            or parallel.use_sequence_parallel_moe
        ):
            return super().capture()
        # The input-preparation kernel rewrites this existing device slot with
        # the last non-rejected row before each first-draft replay.
        with enable(self.last_token_indices[:1], self.num_speculative_steps + 1):
            super().capture()

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        language_model = (
            target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        )
        target = getattr(language_model, "model", None)
        if getattr(target, "replicated_mtp_target_embedding", False) is True:
            embedding = target.embed_tokens
            draft_embedding = self.model.model.embed_tokens
            logger.info(
                "GLM low-latency target embedding: shape=%s target_tp=%s draft_tp=%s same_module=%s same_storage=%s",
                tuple(embedding.weight.shape),
                embedding.tp_size,
                draft_embedding.tp_size,
                embedding is draft_embedding,
                embedding.weight.data_ptr() == draft_embedding.weight.data_ptr(),
            )
