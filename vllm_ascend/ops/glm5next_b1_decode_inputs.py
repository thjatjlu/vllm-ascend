# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CANNBot DSL prototype for preparing one GLM5.3 MTP5 verification query.

The caller must establish one real request, six scheduled tokens, five draft
tokens, and one bonus token before launch. Both host-computed prefix sums must
be ``[0, 6]`` for the request, and ``seq_lens`` must have capacity one. Use the
original input preparation for adaptive verification or any other layout.
The scheduler still enforces the model-length budget. The prototype consumes
existing inputs and writes the four existing outputs on the current NPU stream.
"""

import cannbotdsl as cb
from cannbotdsl import TensorSpec, dtypes, host, kernel, vf
from cannbotdsl.ops import simt

MTP5_DRAFT_TOKENS = 5
MTP5_QUERY_TOKENS = 1 + MTP5_DRAFT_TOKENS
SIMT_THREADS = 32


@kernel
class PrepareB1DecodeInputs:
    def __call__(
        self,
        positions,
        seq_lens,
        input_ids,
        logits_indices,
        request_indices,
        computed_tokens,
        prefill_lengths,
        sampled_tokens,
        draft_tokens,
    ):
        with vf(mode="simt", thread=SIMT_THREADS):
            lane = dtypes.int64(simt.thread_idx()[0])
            if lane < MTP5_QUERY_TOKENS:
                request = request_indices[0]
                first_position = computed_tokens[request]
                seq_len = first_position + dtypes.int32(MTP5_QUERY_TOKENS)

                # There are no inactive request rows to zero for max_num_seqs=1.
                if lane == 0:
                    seq_lens[0] = seq_len
                positions[lane] = dtypes.int64(first_position + dtypes.int32(lane))
                logits_indices[lane] = lane

                # A Q6 query can straddle the prefill boundary. The original
                # op preserves the first input when it belongs to the prompt.
                prefill_len = prefill_lengths[request]
                if seq_len > prefill_len:
                    if lane == 0:
                        if first_position >= prefill_len:
                            input_ids[lane] = dtypes.int32(sampled_tokens[request, 0])
                    else:
                        input_ids[lane] = dtypes.int32(draft_tokens[request, lane - 1])


@host
def _run(
    positions,
    seq_lens,
    input_ids,
    logits_indices,
    request_indices,
    computed_tokens,
    prefill_lengths,
    sampled_tokens,
    draft_tokens,
):
    PrepareB1DecodeInputs()[1](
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


def build_b1_decode_inputs(token_capacity: int, request_capacity: int):
    """Compile the fixed Q6 program for dense, contiguous NPU buffers.

    ``token_capacity`` is the length of both persistent token buffers.
    ``request_capacity`` is the request-state capacity (distinct from the
    one active request in this kernel). Compile before ACL graph capture.
    For correctness checks, invoke the DSL 0.8.4 callable with tensors in
    ``_run`` argument order and a six-element int64 ``logits_indices`` output.
    That callable drains the TorchNPU task queue at submission. A production
    low-latency integration needs to enqueue the compiled entry from the
    existing task queue to preserve host and device overlap.
    """
    if token_capacity < MTP5_QUERY_TOKENS or request_capacity < 1:
        raise ValueError("MTP5 Q6 needs room for six tokens and one request")
    return cb.compile(
        _run,
        TensorSpec((token_capacity,), dtypes.int64),
        TensorSpec((1,), dtypes.int32),
        TensorSpec((token_capacity,), dtypes.int32),
        TensorSpec((MTP5_QUERY_TOKENS,), dtypes.int64),
        TensorSpec((1,), dtypes.int64),
        TensorSpec((request_capacity,), dtypes.int32),
        TensorSpec((request_capacity,), dtypes.int32),
        TensorSpec((request_capacity, 1), dtypes.int64),
        TensorSpec((request_capacity, MTP5_DRAFT_TOKENS), dtypes.int64),
    )
