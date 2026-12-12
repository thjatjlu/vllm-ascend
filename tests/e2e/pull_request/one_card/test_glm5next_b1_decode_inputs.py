# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.worker.gpu.input_batch import combine_sampled_and_draft_tokens, prepare_pos_seq_lens

from vllm_ascend.device.device_config import is_950

pytestmark = pytest.mark.skipif(not is_950(), reason="The CANNBot DSL MTP5 Q6 prototype targets A5")

TOKEN_CAPACITY = 8192
QUERY_LENGTH = 6
MAX_MODEL_LEN = 1_048_576


@pytest.fixture(scope="module", params=(1, 2))
def q6_program(request):
    pytest.importorskip("cannbotdsl")
    from vllm_ascend.ops.glm5next_b1_decode_inputs import build_b1_decode_inputs

    return request.param, build_b1_decode_inputs(TOKEN_CAPACITY, request.param)


@pytest.mark.parametrize(
    ("first_position", "prefill_len"),
    [
        pytest.param(127, 126, id="decode"),
        pytest.param(127, 128, id="prompt-tail"),
        pytest.param(127, 133, id="prefill-end"),
        pytest.param(127, 135, id="prefill"),
        pytest.param(MAX_MODEL_LEN - QUERY_LENGTH, MAX_MODEL_LEN - QUERY_LENGTH, id="context-1m"),
    ],
)
def test_matches_original_q6_preparation(q6_program, first_position, prefill_len):
    request_capacity, program = q6_program
    request_slot = request_capacity - 1
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        request_indices = torch.tensor([request_slot], dtype=torch.int64, device="npu")
        computed_tokens = torch.tensor([0] * request_slot + [first_position], dtype=torch.int32, device="npu")
        prefill_lengths = torch.tensor([0] * request_slot + [prefill_len], dtype=torch.int32, device="npu")
        sampled_tokens = torch.arange(101, 101 + request_capacity, dtype=torch.int64, device="npu").view(-1, 1)
        draft_width = QUERY_LENGTH - 1
        draft_tokens = torch.arange(201, 201 + request_capacity * draft_width, dtype=torch.int64, device="npu")
        draft_tokens = draft_tokens.view(-1, draft_width)
        query_start_loc = torch.tensor([0, QUERY_LENGTH], dtype=torch.int32, device="npu")
        cu_num_logits = query_start_loc.clone()

        positions = torch.full((TOKEN_CAPACITY,), -10, dtype=torch.int64, device="npu")
        seq_lens = torch.full((1,), -11, dtype=torch.int32, device="npu")
        input_ids = torch.arange(TOKEN_CAPACITY, dtype=torch.int32, device="npu")
        logits_indices = torch.full((QUERY_LENGTH,), -12, dtype=torch.int64, device="npu")
        expected_positions = positions.clone()
        expected_seq_lens = seq_lens.clone()
        expected_input_ids = input_ids.clone()

        prepare_pos_seq_lens(request_indices, query_start_loc, computed_tokens, expected_positions, expected_seq_lens)
        expected_logits_indices = combine_sampled_and_draft_tokens(
            expected_input_ids,
            request_indices,
            sampled_tokens,
            query_start_loc,
            expected_seq_lens,
            prefill_lengths,
            draft_tokens,
            cu_num_logits,
            QUERY_LENGTH,
        )

        program(
            positions,
            seq_lens,
            input_ids,
            logits_indices,
            request_indices,
            computed_tokens,
            prefill_lengths,
            sampled_tokens,
            draft_tokens,
        )
    stream.synchronize()

    for actual, expected in (
        (positions, expected_positions),
        (seq_lens, expected_seq_lens),
        (input_ids, expected_input_ids),
        (logits_indices, expected_logits_indices),
    ):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
