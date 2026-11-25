# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The FFN chain (FFN up + GELU -> MXFP6 -> FFN down + gated residual, one persistent launch)
against the same two host GEMMs launched one after the other: bit for bit, over two calls
(the counters are monotonic per call)."""

import pytest
import torch

import aiter
from aiter.jit.utils.chip_info import get_cu_num


@pytest.mark.parametrize("m", [1000, 9472])
@torch.no_grad()
def test_ffn_chain_matches_two_kernels(m):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w, host_weight_order
    from aiter.ops.flydsl.kernels.gemm_a6w6_chain import compile_a6w6_ffn_chain
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    k, hidden, n = 5120, 13824, 5120
    cu = get_cu_num()
    g = torch.Generator(device="cuda").manual_seed(m)
    w1 = (torch.randn(hidden, k, device="cuda", generator=g) * k**-0.5).to(torch.bfloat16)
    w2 = (torch.randn(n, hidden, device="cuda", generator=g) * hidden**-0.5).to(torch.bfloat16)
    b1, b1s = aiter.quant_mxfp6_gemm(w1[host_weight_order(hidden).to(w1.device)])
    b2, b2s = aiter.quant_mxfp6_gemm(w2[host_weight_order(n).to(w2.device)])
    cols1 = torch.cat([torch.ones(hidden, device="cuda"), torch.randn(hidden, device="cuda", generator=g) * 0.1])
    cols2 = torch.cat([torch.ones(n, device="cuda"), torch.randn(n, device="cuda", generator=g) * 0.1])
    gate = (torch.randn(n, device="cuda", generator=g) * 0.5).contiguous()
    ref_h, ref_hs = aiter.quant_mxfp6_gemm(torch.zeros(m, hidden, dtype=torch.bfloat16, device="cuda"))
    dummy = torch.zeros(1, device="cuda")
    st = fx.Stream(torch.cuda.current_stream())
    up = compile_a6w6_host_4w(K=k, num_cu=cu, bias=True, out_a=True, gelu=True, out_c=False)
    down = compile_a6w6_host_4w(K=hidden, num_cu=cu, bias=True, residual_gate=True)
    chain = compile_a6w6_ffn_chain(k, hidden, n, cu)
    counters = torch.zeros((m + 255) // 256, dtype=torch.int32, device="cuda")
    h, hs = torch.zeros_like(ref_h), torch.zeros_like(ref_hs)
    for epoch in (1, 2):
        x = (torch.randn(m, k, device="cuda", generator=g)).to(torch.bfloat16)
        res = (torch.randn(m, n, device="cuda", generator=g) * 3).to(torch.bfloat16)
        a, a_s = aiter.quant_mxfp6_gemm(x)
        h0, h0s = torch.zeros_like(ref_h), torch.zeros_like(ref_hs)
        _run_compiled(up, a.view(-1), b1.view(-1), dummy, a_s.view(-1), b1s.view(-1), cols1, dummy, dummy, dummy,
                      h0.data_ptr(), h0s.data_ptr(), m, hidden, st)
        want = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        _run_compiled(down, h0.view(-1), b2.view(-1), want.view(-1), h0s.view(-1), b2s.view(-1), cols2, dummy, dummy,
                      dummy, res.data_ptr(), gate.data_ptr(), m, n, st)
        got = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        _run_compiled(chain, a.view(-1), a_s.view(-1), b1.view(-1), b1s.view(-1), cols1, h.view(-1), hs.view(-1),
                      b2.view(-1), b2s.view(-1), cols2, got.view(-1), h.data_ptr(), hs.data_ptr(), res.data_ptr(),
                      gate.data_ptr(), counters.data_ptr(), epoch, m, st)
        torch.cuda.synchronize()
        assert int(counters.min()) == epoch * (hidden // 256), f"counters {counters.tolist()[:4]} after call {epoch}"
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"chain differs on call {epoch}"
