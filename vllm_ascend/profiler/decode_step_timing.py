# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Bounded timing for V2 single-request MTP decode, outside compiled graphs."""

import json
import math
import os
import threading
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from statistics import median
from time import monotonic_ns
from typing import Any

from vllm.logger import logger

_WARM_STEPS = 12
_MAIN_QUERY = 6
_MTP_STEPS = 5
_EVENTS_PER_ROW = 2 + 2 * _MTP_STEPS


@dataclass
class _Step:
    number: int
    request: str
    events: list[Any]
    host_ns: dict[str, int] = field(default_factory=dict)
    stream: tuple[int, int] | None = None
    main_calls: int = 0
    draft_starts: int = 0
    draft_ends: int = 0
    draft_replays: int = 0
    draft_argmax_calls: int = 0
    record_host_ns: int = 0
    graph_eligible: bool = False


class DecodeStepTiming:
    """Submit events on the existing stream and read them after the window."""

    def __init__(self, runner, npu, count: int, output_dir: Path, record_step=None):
        self.runner = runner
        self.npu = npu
        self.count = count
        self.output_dir = output_dir
        self.record_step = record_step
        self.rank = runner.vllm_config.parallel_config.rank
        self.thread = threading.get_ident()
        self.step = 0
        self.warm_steps = 0
        self.rows: list[_Step] = []
        self.current: _Step | None = None
        self.phase: str | None = None
        self.hooks: list[tuple[Any, str, Any, Any]] = []
        self.finished = False
        self.events = [[npu.Event(enable_timing=True) for _ in range(_EVENTS_PER_ROW)] for _ in range(count + 1)]

    def attach(self) -> None:
        speculator = self.runner.speculator
        self._wrap(self.runner, "execute_model", self._execute)
        self._wrap(self.runner, "sample_tokens", self._sample_tokens)
        self._wrap(speculator, "propose", self._propose)
        self._wrap(self.npu.NPUGraph, "replay", self._replay)
        self._wrap(speculator, "_run_model", self._draft_forward)
        self._wrap(speculator, "compute_draft_logits", self._draft_logits)
        self._wrap(speculator, "get_draft_top_tokens", self._draft_top_tokens)
        model_state = getattr(self.runner, "model_state", None)
        for target, method, name in (
            (self.runner, "gather_batch_req_state", "request_state"),
            (self.runner, "prepare_inputs", "input_prepare"),
            (self.runner, "_update_seq_lens_cpu", "cpu_length_update"),
            (self.runner, "prepare_attn", "slot_prepare"),
            (model_state, "preprocess_state", "recurrent_state_prepare"),
            (model_state, "prepare_attn", "attn_metadata"),
            (model_state, "prepare_inputs_embeds", "embedding_prepare"),
            (getattr(self.runner, "cudagraph_manager", None), "run_fullgraph", "target_graph_manager"),
        ):
            if hasattr(target, method):
                self._wrap(target, method, self._host_span(name))

    def _host_span(self, name):
        begin_name = f"{name}_begin"
        end_name = f"{name}_end"

        def measure(original, *args, **kwargs):
            row = self.current
            if self.phase != "main" or row is None:
                return original(*args, **kwargs)
            row.host_ns[begin_name] = monotonic_ns()
            try:
                return original(*args, **kwargs)
            finally:
                row.host_ns[end_name] = monotonic_ns()

        return measure

    def _wrap(self, obj, name, callback) -> None:
        original = getattr(obj, name)

        @wraps(original)
        def wrapper(*args, **kwargs):
            if self.finished or threading.get_ident() != self.thread:
                return original(*args, **kwargs)
            return callback(original, *args, **kwargs)

        setattr(obj, name, wrapper)
        self.hooks.append((obj, name, original, wrapper))

    def _stop(self) -> None:
        self.finished = True
        for obj, name, original, wrapper in reversed(self.hooks):
            if getattr(obj, name) is wrapper:
                setattr(obj, name, original)
        self.hooks.clear()

    def _probe(self, fn, *args) -> None:
        try:
            fn(*args)
        except Exception:
            self._stop()
            logger.exception("Decode timing stopped after a probe error on rank %s", self.rank)

    def _execute(self, original, scheduler_output, *args, **kwargs):
        dummy = kwargs.get("dummy_run", len(args) > 1 and args[1])
        if dummy or kwargs.get("is_profile", False):
            return original(scheduler_output, *args, **kwargs)
        self._probe(self._begin, scheduler_output)
        try:
            trace = (
                self.record_step(f"DecodeStepTiming/step={self.current.number}")
                if self.record_step is not None and self.current is not None
                else nullcontext()
            )
            with trace:
                result = original(scheduler_output, *args, **kwargs)
            if self.current is not None:
                self._probe(self._classify)
            if not self.finished and len(self.rows) == self.count + 1:
                # Submit the closing target graph and its parameter updates
                # before synchronizing any measurement event.
                self._probe(self._export)
                self._stop()
            return result
        finally:
            self.phase = None

    def _classify(self) -> None:
        state = self.runner.execute_model_state
        batch = None if state is None else state.input_batch
        self.current.graph_eligible = (
            batch is not None and batch.decode_graph_eligible and not batch.has_prefill and batch.num_reqs == 1
        )

    def _begin(self, scheduler_output) -> None:
        self.step += 1
        self.current = None
        self.phase = None
        # Read only the scheduler's existing host-side request map.
        requests = scheduler_output.num_scheduled_tokens
        if len(requests) != 1 or scheduler_output.total_num_scheduled_tokens != _MAIN_QUERY:
            return
        if self.warm_steps < _WARM_STEPS:
            self.warm_steps += 1
            if self.warm_steps == 1:
                stream = self.npu.current_stream()
                for events in self.events:
                    for event in events:
                        event.record(stream)
            return
        row = _Step(self.step, next(iter(requests)), self.events[len(self.rows)])
        row.host_ns["execute_begin"] = monotonic_ns()
        self.rows.append(row)
        self.current = row
        self.phase = "main"

    def _mark(self, row, index: int, name: str) -> None:
        stream = self.npu.current_stream()
        key = (stream.device_index, stream.stream_id)
        if row.stream is None:
            row.stream = key
        elif row.stream != key:
            raise RuntimeError("decode timing boundaries changed submission stream")
        begin = monotonic_ns()
        row.host_ns[name] = begin
        # Label one complete cycle and its closing event for independent
        # pairing with the CANN trace. The remaining rows have no event scopes.
        if self.record_step is not None and len(self.rows) <= 2:
            with self.record_step(f"DecodeStepTiming/event={row.number}:{name}"):
                row.events[index].record(stream)
        else:
            row.events[index].record(stream)
        row.record_host_ns += monotonic_ns() - begin

    def _propose(self, original, *args, **kwargs):
        if self.current is None:
            return original(*args, **kwargs)
        row = self.current
        row.host_ns["propose_begin"] = monotonic_ns()
        self.phase = "draft"
        try:
            return original(*args, **kwargs)
        finally:
            row.host_ns["propose_end"] = monotonic_ns()
            self.phase = None

    def _sample_tokens(self, original, *args, **kwargs):
        row = self.current
        try:
            return original(*args, **kwargs)
        finally:
            if row is not None:
                row.host_ns["sampler_end"] = monotonic_ns()

    def _begin_draft(self, row) -> None:
        index = row.draft_starts
        if index != row.draft_ends or index >= _MTP_STEPS:
            raise RuntimeError("unmatched draft start")
        self._mark(row, 2 + index * 2, f"draft_{index + 1}_begin")
        row.draft_starts += 1

    def _end_draft(self, row) -> None:
        index = row.draft_ends
        if row.draft_starts != index + 1:
            raise RuntimeError("unmatched draft completion")
        self._mark(row, 3 + index * 2, f"draft_{index + 1}_end")
        row.draft_ends += 1

    def _draft_forward(self, original, *args, **kwargs):
        if self.phase == "draft" and self.current is not None:
            self._probe(self._begin_draft, self.current)
        return original(*args, **kwargs)

    def _draft_logits(self, original, *args, **kwargs):
        result = original(*args, **kwargs)
        if self.phase == "draft" and self.current is not None:
            self._probe(self._end_draft, self.current)
        return result

    def _draft_top_tokens(self, original, *args, **kwargs):
        result = self._draft_logits(original, *args, **kwargs)
        if self.phase == "draft" and self.current is not None:
            self.current.draft_argmax_calls += 1
        return result

    def _replay(self, original, graph, *args, **kwargs):
        row = self.current
        if self.phase == "main" and row is not None:
            row.main_calls += 1
            if row.main_calls == 1:
                self._probe(self._mark, row, 0, "main_begin")
        elif self.phase == "draft" and row is not None:
            row.draft_replays += 1
            self._probe(self._begin_draft, row)
        result = original(graph, *args, **kwargs)
        if not self.finished and row is not None:
            if self.phase == "main" and row.main_calls == 1:
                self._probe(self._mark, row, 1, "main_end")
            elif self.phase == "draft":
                self._probe(self._end_draft, row)
        return result

    def _export(self) -> None:
        rows = []
        for row, successor in zip(self.rows, self.rows[1:]):
            if (
                not row.graph_eligible
                or row.main_calls != 1
                or not row.draft_ends
                or row.draft_ends != row.draft_starts
                or (not row.draft_replays and row.draft_ends != _MTP_STEPS)
                or successor.number != row.number + 1
                or successor.request != row.request
                or successor.main_calls != 1
                or successor.stream != row.stream
            ):
                continue
            events = row.events
            end = events[1 + 2 * row.draft_ends]
            sections = {
                "main_ms": events[0].elapsed_time(events[1]),
                "main_to_draft_ms": events[1].elapsed_time(events[2]),
                "draft_window_ms": events[2].elapsed_time(end),
                "draft_to_main_ms": end.elapsed_time(successor.events[0]),
                "cycle_ms": events[0].elapsed_time(successor.events[0]),
                "outside_main_ms": events[1].elapsed_time(successor.events[0]),
            }
            if not all(math.isfinite(x) and x >= 0 for x in sections.values()):
                continue
            rows.append(
                {
                    "step": row.number,
                    **sections,
                    "draft_replays": row.draft_replays,
                    "draft_argmax_calls": row.draft_argmax_calls,
                    "record_host_ns": row.record_host_ns,
                    "draft_sections_ms": [
                        events[2 + 2 * i].elapsed_time(events[3 + 2 * i]) for i in range(row.draft_ends)
                    ],
                    "host_mono_ns": row.host_ns,
                }
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"rank_{self.rank}_pid{os.getpid()}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(
                {"sampled_steps": self.count, "invalid_cycles": self.count - len(rows), "rows": rows},
                indent=2,
            ),
            encoding="utf-8",
        )
        temp.replace(path)
        if rows:
            logger.info(
                "Decode step timing rank=%d valid=%d/%d outside_main_p50_ms=%.3f file=%s",
                self.rank,
                len(rows),
                self.count,
                median(row["outside_main_ms"] for row in rows),
                path,
            )
        else:
            logger.warning("Decode step timing found no consecutive steady samples on rank %d", self.rank)


def install_decode_step_timing(runner, count: int, *, trace_steps: bool = False) -> None:
    import torch

    speculator = getattr(runner, "speculator", None)
    if (
        speculator is None
        or speculator.method != "mtp"
        or speculator.num_speculative_steps != _MTP_STEPS
        or runner.max_num_reqs != 1
    ):
        logger.warning("Decode step timing requires V2 single-request MTP with five draft tokens")
        return
    timing = None
    try:
        record_step = torch.profiler.record_function if trace_steps else None
        timing = DecodeStepTiming(runner, torch.npu, count, Path.cwd() / "decode-step-timing", record_step)
        timing.attach()
    except Exception:
        if timing is not None:
            timing._stop()
        logger.exception("Could not attach decode step timing; inference continues")
