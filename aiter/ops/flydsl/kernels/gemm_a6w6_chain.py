# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Two chained A6W6 GEMMs in one persistent launch: an FFN (up with bias + tanh GELU, its
output stored as the down projection's MXFP6 A; down with bias and a gated residual).

The main loop and epilogues are ``gemm_a6w6_4wave_host``'s. Each workgroup runs its FFN-up
tiles (round robin over the grid), then its FFN-down tiles. A finished up tile adds one to
its row block's counter (agent-scope release); a down tile first waits until its row block
has every up tile (wave 0 polls, one acquire, barrier). A workgroup only waits on a down
tile after its own up tiles, and every up tile precedes every down tile, so the wait
always ends. The down projection starts on finished row blocks while the last up tiles
run, and nothing drains in between.

Counters are monotonic across calls: call ``epoch`` (1, 2, ...) waits for ``epoch`` times
the up row block's tile count, so they never need resetting.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from aiter.jit.utils.chip_info import get_cdna4_num_xcds
from aiter.ops.flydsl.kernels.communication_ops_utils import spin_until_ge_i32_system
from aiter.ops.flydsl.kernels.gemm_a6w6_4wave import (
    B_OFFSET,
    BLOCK_K,
    BLOCK_M,
    BLOCK_N,
    N_WAVES,
    PADK,
    SCALE_TILE_BYTES,
    SCALES_OFFSET,
    STAGE_BYTES,
    STAGES,
    TILE_BYTES,
    TILE_VMEM,
    WAVE_ROWS,
    WAVE_TILES,
    G2SOperand,
    G2SScales,
    Schedule,
    _lds_load,
    _mfma,
    _read_operand,
)
from aiter.ops.flydsl.kernels.gemm_a8w8_8wave import _xcd_swizzle_any
from aiter.ops.flydsl.kernels.gemm_a8w8_int8_4wave import StoreCInt8Rows, _global_ptr, _mfma_drain
from aiter.ops.flydsl.kernels.kernels_common import set_slp_vectorize_once_used
from aiter.ops.flydsl.kernels.mxfp6_a_store import StoreAMxfp6


@flyc.jit
def _wait_row_block(counter, target, wave_id):
    """Down tile: wait until its row block's counter reaches ``target`` (wave 0 polls with
    plain loads and acquires once; the barrier holds the other waves)."""
    if wave_id == fx.Int32(0):
        spin_until_ge_i32_system(counter, fx.Int32(target), acquire=False)
        spin_until_ge_i32_system(counter, fx.Int32(target), acquire=True)
    fx.barrier()


def _phase_consts(K):
    k_tiles = K // BLOCK_K
    loading = k_tiles - STAGES
    trips = max(0, (loading - 1) // STAGES)
    return dict(K_TILES=k_tiles, NK_PAD=k_tiles + PADK, LOADING=loading, TRIPS=trips, STATIC_FROM=1 + trips * STAGES)


def compile_a6w6_ffn_chain(K: int, hidden: int, N: int, num_cu: int, xcd_swizzle: int = 8, mblk_n: int = 2,
                           bar: int | None = 8, _release_scope: str = "agent"):
    """FFN chain: ``x [M, K]`` (MXFP6 A) -> up ``[hidden, K]`` + bias, GELU -> MXFP6 ``H`` ->
    down ``[N, hidden]`` + bias, ``out = bf16(residual + gate * down)``. Weights in the host's
    row order (``host_weight_order``). Launch with ``launch(A, A_scale, B1, B1_scale, Cols1,
    H, H_scale, B2, B2_scale, Cols2, C, residual, gate, counters, epoch, c_m, stream)``; ``H``
    and its scales sized and zeroed as ``quant_mxfp6_gemm`` sizes them for ``[c_m, hidden]``,
    ``counters`` Int32 ``[ceil(c_m / 256)]`` zeroed once."""
    assert K % BLOCK_K == 0 and hidden % BLOCK_N == 0 and N % BLOCK_N == 0
    sched = Schedule(mblk_n, bar)
    P1, P2 = _phase_consts(K), _phase_consts(hidden)
    NB1, NB2 = hidden // BLOCK_N, N // BLOCK_N
    num_xcds = get_cdna4_num_xcds() if xcd_swizzle > 0 else 8
    _kname = f"flydsl_a6w6_ffn_chain_{sched.tag}_k{K}_h{hidden}_n{N}_p{num_cu}_1x{xcd_swizzle}" + (
        "" if _release_scope == "agent" else f"_rel{_release_scope}"
    )
    # Experiment only: "workgroup" drops the L2 write-back of the release (not coherent across XCDs).
    scope = fx.rocdl.SyncScope.Agent if _release_scope == "agent" else fx.rocdl.SyncScope.Workgroup

    @fx.struct
    class SharedStorage:
        stage_0: fx.Array[fx.Int8, STAGE_BYTES, 16]
        stage_1: fx.Array[fx.Int8, STAGE_BYTES, 16]
        stage_2: fx.Array[fx.Int8, STAGE_BYTES, 16]

    @flyc.kernel(name=_kname, known_block_size=[N_WAVES * 64, 1, 1])
    def kernel_chain(
        A: fx.Tensor,
        A_scale: fx.Tensor,
        B1: fx.Tensor,
        B1_scale: fx.Tensor,
        Cols1: fx.Tensor,
        H: fx.Tensor,
        H_scale: fx.Tensor,
        B2: fx.Tensor,
        B2_scale: fx.Tensor,
        Cols2: fx.Tensor,
        C: fx.Tensor,
        h_packed: fx.Int64,
        h_scales: fx.Int64,
        residual: fx.Int64,
        gate: fx.Int64,
        counters: fx.Int64,
        epoch: fx.Int32,
        c_m: fx.Int32,
    ):
        m_blocks = (c_m + (BLOCK_M - 1)) // BLOCK_M
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        stage_ptrs = [lds.stage_0.ptr, lds.stage_1.ptr, lds.stage_2.ptr]
        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 2
        wave_n = wave_id % 2
        grid = fx.Int32(num_cu)
        block0 = fx.Int32(fx.block_idx.x)

        store1 = StoreCInt8Rows(
            Cols1, Cols1, C, c_m, fx.Int32(hidden), None, WAVE_TILES, WAVE_TILES,
            has_bias=True, fp32_acc=True, gelu=True,
            a_out=StoreAMxfp6(h_packed, h_scales, c_m, fx.Int32(hidden), lane_id), c_out=False,
        )
        store2 = StoreCInt8Rows(
            Cols2, Cols2, C, c_m, fx.Int32(N), None, WAVE_TILES, WAVE_TILES,
            has_bias=True, fp32_acc=True, residual=residual, gate=gate,
        )

        def coords(block, nb):
            return _xcd_swizzle_any(m_blocks, nb, xcd_swizzle, block, num_xcds)

        def read_scales(stage):
            ptr = stage_ptrs[stage]
            return (
                _lds_load(ptr, SCALES_OFFSET + wave_m * 512 + lane_id * 8, 8),
                _lds_load(ptr, SCALES_OFFSET + SCALE_TILE_BYTES + wave_n * 512 + lane_id * 8, 8),
            )

        def read_a(stage, i):
            return _read_operand(stage_ptrs[stage], 0, wave_m * WAVE_TILES + i, lane_id)

        def read_b(stage, j):
            return _read_operand(stage_ptrs[stage], B_OFFSET, wave_n * WAVE_TILES + j, lane_id)

        def flat_state(accs, a_ops, b_ops, scales):
            return [accs[i][j] for i in range(WAVE_TILES) for j in range(WAVE_TILES)] + list(a_ops) + list(b_ops) + list(scales)

        def unflat_state(values):
            values = list(values)
            accs = [[values.pop(0) for _ in range(WAVE_TILES)] for _ in range(WAVE_TILES)]
            a_ops = [values.pop(0) for _ in range(WAVE_TILES)]
            b_ops = [values.pop(0) for _ in range(WAVE_TILES)]
            return accs, a_ops, b_ops, (values.pop(0), values.pop(0))

        def loads(Aop, Aop_scale, Bop, Bop_scale, nk_pad, block_m, block_n):
            a_row = fx.Int32(block_m) * nk_pad
            b_row = fx.Int32(block_n) * nk_pad
            g2s = (
                G2SOperand(Aop, wave_id, stage_ptrs, 0, a_row * TILE_BYTES, lane_id, False),
                G2SOperand(Bop, wave_id, stage_ptrs, B_OFFSET, b_row * TILE_BYTES, lane_id, False),
            )
            g2s_scales = G2SScales(Aop_scale, Bop_scale, wave_id, stage_ptrs, a_row, b_row, lane_id, True)

            def tile_vmem(t, stage):
                return g2s[0].ops(t, stage) + g2s[1].ops(t, stage) + g2s_scales.ops(t, stage)

            return tile_vmem

        def make_k_tile(tile_vmem):
            def k_tile(accs, a_ops, b_ops, scales, stage, has_next, vmem_wait, prefetch):
                next_stage = (stage + 1) % STAGES
                new_a = [None] * WAVE_TILES
                new_b = [None] * WAVE_TILES
                new_scales = None
                sa = (Vec(scales[0])[0], Vec(scales[0])[1])
                sb = (Vec(scales[1])[0], Vec(scales[1])[1])
                vmem = [] if prefetch is None else tile_vmem(*prefetch)
                for idx, (j, i) in enumerate(sched.order):
                    accs[i][j] = _mfma(a_ops[i], b_ops[j], sa[i // 4], sb[j // 4], i, j, accs[i][j])
                    fx.rocdl.sched_barrier(0)
                    if const_expr(not has_next or idx < sched.bar):
                        continue
                    if const_expr(idx == sched.bar):
                        fx.rocdl.s_waitcnt(vmcnt=vmem_wait, lgkmcnt=0)
                        fx.rocdl.sched_barrier(0)
                        fx.rocdl.s_barrier()
                        fx.rocdl.sched_barrier(0)
                        new_scales = read_scales(next_stage)
                        fx.rocdl.sched_barrier(0)
                    if const_expr(len(vmem) > 0 and idx in sched.vmem_slots):
                        vmem.pop(0)()
                        fx.rocdl.sched_barrier(0)
                    for jj in range_constexpr(WAVE_TILES):
                        if const_expr(new_b[jj] is None and sched.last_b[jj] <= idx):
                            new_b[jj] = read_b(next_stage, jj)
                            fx.rocdl.sched_barrier(0)
                    for ii in range_constexpr(WAVE_TILES):
                        if const_expr(new_a[ii] is None and sched.last_a[ii] <= idx):
                            new_a[ii] = read_a(next_stage, ii)
                            fx.rocdl.sched_barrier(0)
                while const_expr(len(vmem) > 0):
                    vmem.pop(0)()
                    fx.rocdl.sched_barrier(0)
                return accs, new_a, new_b, new_scales

            return k_tile

        def static_step(k_tile, P, accs, a_ops, b_ops, scales, t):
            return k_tile(
                accs, a_ops, b_ops, scales, t % STAGES, t + 1 < P["K_TILES"],
                TILE_VMEM if t + 2 < P["K_TILES"] else 0,
                (t + STAGES, t % STAGES) if t < P["LOADING"] else None,
            )

        def prologue(tile_vmem):
            for t in range_constexpr(STAGES):
                for op in tile_vmem(t, t):
                    op()
            fx.rocdl.s_waitcnt(vmcnt=(STAGES - 1) * TILE_VMEM)
            fx.rocdl.s_barrier()
            scales = read_scales(0)
            a_ops = [read_a(0, i) for i in range_constexpr(WAVE_TILES)]
            b_ops = [read_b(0, j) for j in range_constexpr(WAVE_TILES)]
            return [[None] * WAVE_TILES for _ in range(WAVE_TILES)], a_ops, b_ops, scales

        # --- Phase 1: FFN up (+ bias, GELU), stored as the down projection's MXFP6 A. ---
        tiles1 = m_blocks * NB1
        for block, bstate in range(block0, tiles1, grid, init=[fx.Int32(0)]):
            block = fx.Int32(block)
            block_m, block_n = coords(block, NB1)
            row_base = fx.Int32(block_m) * BLOCK_M + wave_m * WAVE_ROWS
            col_base = fx.Int32(block_n) * BLOCK_N + wave_n * WAVE_ROWS
            tile_vmem = loads(A, A_scale, B1, B1_scale, P1["NK_PAD"], block_m, block_n)
            k_tile = make_k_tile(tile_vmem)
            accs, a_ops, b_ops, scales = prologue(tile_vmem)
            accs, a_ops, b_ops, scales = static_step(k_tile, P1, accs, a_ops, b_ops, scales, 0)
            if const_expr(P1["TRIPS"] > 0):
                for trip, state in range(0, P1["TRIPS"], 1, init=flat_state(accs, a_ops, b_ops, scales)):
                    accs, a_ops, b_ops, scales = unflat_state(state)
                    t0 = fx.Int32(trip) * STAGES + 1
                    for u in range_constexpr(STAGES):
                        accs, a_ops, b_ops, scales = k_tile(
                            accs, a_ops, b_ops, scales, (1 + u) % STAGES, True, TILE_VMEM,
                            (t0 + u + STAGES, (1 + u) % STAGES),
                        )
                    results = yield flat_state(accs, a_ops, b_ops, scales)
                accs, a_ops, b_ops, scales = unflat_state(results)
            epi = []
            for t in range_constexpr(P1["STATIC_FROM"], P1["K_TILES"]):
                if const_expr(t == P1["K_TILES"] - 1):
                    epi = [op() for op in store1.scale_load_ops(row_base, col_base)]
                    fx.rocdl.sched_barrier(0)
                accs, a_ops, b_ops, scales = static_step(k_tile, P1, accs, a_ops, b_ops, scales, t)
            fx.rocdl.s_waitcnt(vmcnt=0)
            store1.store_tiles(_mfma_drain(accs), row_base, col_base, epi)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            if fx.thread_idx.x == 0:
                fx.atomic_add(
                    _global_ptr(counters + fx.Int64(block_m) * 4, fx.Int32),
                    fx.Int32(1),
                    syncscope=scope,
                    ordering=fx.AtomicOrdering.Release,
                )
            _ = yield [bstate[0]]

        # --- Phase 2: FFN down (+ bias), out = bf16(residual + gate * down). ---
        tiles2 = m_blocks * NB2
        rem = (block0 - tiles1 % grid + grid) % grid  # this workgroup's turn in the shared round robin
        for block, bstate in range(rem, tiles2, grid, init=[fx.Int32(0)]):
            block = fx.Int32(block)
            block_m, block_n = coords(block, NB2)
            row_base = fx.Int32(block_m) * BLOCK_M + wave_m * WAVE_ROWS
            col_base = fx.Int32(block_n) * BLOCK_N + wave_n * WAVE_ROWS
            _wait_row_block(counters + fx.Int64(block_m) * 4, epoch * NB1, fx.Int32(wave_id))
            tile_vmem = loads(H, H_scale, B2, B2_scale, P2["NK_PAD"], block_m, block_n)
            k_tile = make_k_tile(tile_vmem)
            accs, a_ops, b_ops, scales = prologue(tile_vmem)
            accs, a_ops, b_ops, scales = static_step(k_tile, P2, accs, a_ops, b_ops, scales, 0)
            if const_expr(P2["TRIPS"] > 0):
                for trip, state in range(0, P2["TRIPS"], 1, init=flat_state(accs, a_ops, b_ops, scales)):
                    accs, a_ops, b_ops, scales = unflat_state(state)
                    t0 = fx.Int32(trip) * STAGES + 1
                    for u in range_constexpr(STAGES):
                        accs, a_ops, b_ops, scales = k_tile(
                            accs, a_ops, b_ops, scales, (1 + u) % STAGES, True, TILE_VMEM,
                            (t0 + u + STAGES, (1 + u) % STAGES),
                        )
                    results = yield flat_state(accs, a_ops, b_ops, scales)
                accs, a_ops, b_ops, scales = unflat_state(results)
            epi = []
            for t in range_constexpr(P2["STATIC_FROM"], P2["K_TILES"]):
                if const_expr(t == P2["K_TILES"] - 1):
                    epi = [op() for op in store2.scale_load_ops(row_base, col_base)]
                    fx.rocdl.sched_barrier(0)
                accs, a_ops, b_ops, scales = static_step(k_tile, P2, accs, a_ops, b_ops, scales, t)
            fx.rocdl.s_waitcnt(vmcnt=0)
            store2.store_tiles(_mfma_drain(accs), row_base, col_base, epi)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            _ = yield [bstate[0]]

    value_attrs = {"rocdl.waves_per_eu": 1, "rocdl.flat_work_group_size": f"{N_WAVES * 64},{N_WAVES * 64}"}

    @flyc.jit
    def launch(
        A: fx.Tensor,
        A_scale: fx.Tensor,
        B1: fx.Tensor,
        B1_scale: fx.Tensor,
        Cols1: fx.Tensor,
        H: fx.Tensor,
        H_scale: fx.Tensor,
        B2: fx.Tensor,
        B2_scale: fx.Tensor,
        Cols2: fx.Tensor,
        C: fx.Tensor,
        h_packed: fx.Int64,
        h_scales: fx.Int64,
        residual: fx.Int64,
        gate: fx.Int64,
        counters: fx.Int64,
        epoch: fx.Int32,
        c_m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_chain(
            A, A_scale, B1, B1_scale, Cols1, H, H_scale, B2, B2_scale, Cols2, C,
            h_packed, h_scales, residual, gate, counters, epoch, c_m,
            value_attrs=value_attrs,
        ).launch(grid=(num_cu, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    return set_slp_vectorize_once_used(launch, False)
