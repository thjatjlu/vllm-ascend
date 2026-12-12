# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device adapters for the fixed GLM draft indexer TP collective."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _pack(
    ids,
    scores,
    counts,
    out,
    ID_STRIDE: tl.constexpr,
    SCORE_STRIDE: tl.constexpr,
    K: tl.constexpr,
    POOL: tl.constexpr,
    PAGE: tl.constexpr,
    WORLD: tl.constexpr,
    rank,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    raw = tl.load(ids + row * ID_STRIDE + k * POOL)
    cnt = tl.load(counts + row).to(tl.int32)
    local = raw // POOL
    gid = local + (local // PAGE * (WORLD - 1) + rank) * PAGE
    valid = (raw >= 0) & (local < cnt)
    vp = tl.load(scores + row * SCORE_STRIDE + k).to(tl.int32, bitcast=True)
    base = out + (row * K + k) * 2
    tl.store(base, tl.where(valid, gid, -1))
    tl.store(base + 1, vp)


def pack_candidates(native_ids, native_scores, count, pool_size, page_size, world, rank):
    rows, k = count.shape[0], native_scores.shape[-1]
    out = torch.empty((rows, k, 2), dtype=torch.int32, device=native_ids.device)
    block = 128
    _pack[(rows, k // block)](
        native_ids,
        native_scores,
        count,
        out,
        native_ids.stride(0),
        native_scores.stride(0),
        k,
        pool_size,
        page_size,
        world,
        rank,
        block,
    )
    return out


@triton.jit
def _keys(
    data,
    threshold,
    visible,
    out,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    CATEGORY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pair = ((col // K * ROWS + row) * K + col % K) * 2
    gid = tl.load(data + pair)
    bits = tl.load(data + pair + 1)
    score = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    if CATEGORY:
        kth = tl.load(threshold + row * K)
        short = tl.load(visible + row) < K
        above = (score > kth) | short
        allowed = (gid >= 0) & (above | (score == kth))
        # IDs stay below 262144 pools in the 1M GLM graph.
        val = tl.where(allowed, gid + tl.where(above, 0, 1 << 20), 0x7FFFFFFF)
    else:
        val = tl.where(gid >= 0, score, -2147483648)
    tl.store(out + row * (WORLD * K) + col, val)


@triton.jit
def _expand(chosen, out, K: tl.constexpr, POOL: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    code = tl.load(chosen + row * K + col // POOL)
    gid = code & ((1 << 20) - 1)
    tl.store(out + row * K * POOL + col, tl.where(code == 0x7FFFFFFF, -1, gid * POOL + col % POOL))


def merge_candidates(gathered, visible, pool_size):
    world, rows, k = gathered.shape[:3]
    keys = torch.empty((rows, world * k), dtype=torch.int32, device=gathered.device)
    block = 256
    grid = (rows, world * k // block)
    _keys[grid](gathered, keys, visible, keys, rows, k, world, False, block)
    # A sorted top-k exports the exact threshold to the category-key kernel.
    cutoff = keys.topk(k, sorted=True).values[:, k - 1 :]
    cat = torch.empty_like(keys)
    _keys[grid](gathered, cutoff, visible, cat, rows, k, world, True, block)
    ordered = cat.topk(k, largest=False).values
    out = torch.empty((rows, k * pool_size), dtype=torch.int32, device=gathered.device)
    _expand[(rows, k * pool_size // block)](ordered, out, k, pool_size, block)
    return out


@triton.jit
def _layout(
    pos,
    real_rows,
    table,
    vis,
    counts,
    tables,
    lens,
    ends,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    POOL: tl.constexpr,
    PAGE: tl.constexpr,
    WORLD: tl.constexpr,
    rank,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(real_rows)
    p = tl.load(pos + row, row < ROWS, 0).to(tl.int32)
    visible = tl.where((row < ROWS) & (row < n), tl.maximum(0, p + 1) // POOL, 0)
    stripe = PAGE * WORLD
    num = visible // stripe * PAGE + tl.minimum(PAGE, tl.maximum(0, visible % stripe - rank * PAGE))
    if tl.program_id(1) == 0:
        tl.store(vis + row, visible, row < ROWS)
        tl.store(counts + row, num, row < ROWS)
        tl.store(lens + row, tl.maximum(num, 1))
        tl.store(ends + row, row + 1)
    source = col * WORLD + rank
    page = tl.load(table + source, (col < COLS) & (source < TABLE_WIDTH) & (num > 0), 0)
    tl.store(tables + row * COLS + col, page, col < COLS)


def local_page_inputs(positions, real_rows, table, pool_size, page_size, world, rank):
    rows = positions.shape[0]
    width = table.shape[1]
    cols = max(1, (width - rank + world - 1) // world)
    vis = torch.empty_like(positions)
    counts = torch.empty_like(positions)
    tables = torch.empty((rows + 1, cols), dtype=table.dtype, device=table.device)
    lens = torch.empty((rows + 1,), dtype=torch.int64, device=positions.device)
    ends = torch.empty_like(lens)
    if isinstance(real_rows, int):
        real_rows = torch.tensor([real_rows], dtype=torch.int64, device=positions.device)
    block = 128
    _layout[(rows + 1, triton.cdiv(cols, block))](
        positions,
        real_rows,
        table,
        vis,
        counts,
        tables,
        lens,
        ends,
        rows,
        cols,
        width,
        pool_size,
        page_size,
        world,
        rank,
        block,
    )
    return vis, counts, tables, lens, ends
