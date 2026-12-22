"""DFlash2 draft selection on gfx1250 in five launches after the draft layers (SGLANG_MUSE_DRAFT_SELECT_GFX1250=1).

The stock gfx1250 chain is: lm_head shard GEMM -> local top-k (2 kernels) -> all-gather of the packed keys -> the
gather's permute copy -> merge -> the selector's hidden projection (hipBLASLt, 2 kernels) -> lattice scores (3
inductor kernels + a hipBLASLt bmm) -> uniforms -> walk -> 3 output copies. Here:

* ``lmhead_proj``: one launch computes the lm_head shard logits and the selector's hidden projection ``hp`` (the
  same rows of the draft hidden). The logits use the exact per-column code of ``lmhead_splitk_fp32._lmhead_partial``
  with the same config (bitwise equal); ``hp`` is an in-order FP32 K sum stored as BF16 (hipBLASLt's split-K order
  differs), deterministic and identical on every rank.
* local top-k (``dflash_candidates.topk_packed``) and the all-gather are unchanged, but the gather stays rank-major
  (dim 0), so there is no permute copy.
* ``select_walk``: one program per draft row merges the ranks' keys (the arithmetic of ``_merge_kernel``) and scores
  that slot's 16 x 16 lattice (``_score_edges``: bf16(pred_row * hp) . succ_row with FP32 accumulate, rounded to
  BF16, plus the unary logit; equal to the stock inductor + hipBLASLt bmm bit for bit); then the stock
  ``_selector_walk_kernel`` walks it straight into the caller's token / candidate / q buffers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import CONFIGS as _LMHEAD_CONFIGS
from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import _bm as _lmhead_bm

try:  # per-N head configs (TP4 head shard, N 50512): the same launch config as lmhead_fp32 for this shard
    from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import _cfg as _lmhead_cfg
except ImportError:  # 12-15 file

    def _lmhead_cfg(m: int, n: int):
        return _LMHEAD_CONFIGS[_lmhead_bm(m)]


@triton.jit
def _lmhead_proj_partial(
    X,
    W,
    P,
    N,
    WP,
    PP,
    NP,
    M,
    TILES_N,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pn, pm = tl.program_id(0), tl.program_id(1)
    if pn < TILES_N:
        w_base = W
        p_base = P
        n_lim = N
        n0 = pn * BN
    else:
        w_base = WP
        p_base = PP
        n_lim = NP
        n0 = (pn - TILES_N) * BN
    # The body of lmhead_splitk_fp32._lmhead_partial at SK = 1.
    m = pm * BM + tl.arange(0, BM)
    n = n0 + tl.arange(0, BN)
    k = tl.arange(0, BK)
    ap = X + m[:, None] * K + k[None, :]
    bp = w_base + n[None, :] * K + k[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(K // BK):
        a = tl.load(ap, m[:, None] < M, other=0)
        b = tl.load(bp, n[None, :] < n_lim, other=0.0, cache_modifier=".cg")
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK
    tl.store(
        p_base + m[:, None] * n_lim + n[None, :],
        acc,
        (m[:, None] < M) & (n[None, :] < n_lim),
    )


def lmhead_proj_applies(x: torch.Tensor, w: torch.Tensor, wp: torch.Tensor) -> bool:
    if not (
        x.dim() == 2
        and x.dtype == w.dtype == wp.dtype == torch.bfloat16
        and x.is_contiguous()
        and wp.is_contiguous()
        and w.stride(1) == 1
        and w.stride(0) == w.shape[1]
        and x.shape[1] == w.shape[1] == wp.shape[1]
    ):
        return False
    bm = _lmhead_bm(x.shape[0])
    if bm not in _LMHEAD_CONFIGS or x.shape[0] > 64:
        return False
    bn, bk, sk = _lmhead_cfg(x.shape[0], w.shape[0])[:3]
    return sk == 1 and x.shape[1] % bk == 0


def lmhead_proj(x: torch.Tensor, w: torch.Tensor, wp: torch.Tensor):
    """(x @ w.T, x @ wp.T), both BF16 from FP32 accumulate, in one launch. The first equals
    ``lmhead_fp32(x, w, out_dtype=torch.bfloat16)`` bit for bit."""
    m, k = x.shape
    n, npj = w.shape[0], wp.shape[0]
    cfg = _lmhead_cfg(m, n)
    bn, bk, sk, warps, stages = cfg[:5]
    assert sk == 1
    bm = cfg[5] if len(cfg) > 5 else min(_lmhead_bm(m), 64)
    y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    hp = torch.empty((m, npj), device=x.device, dtype=torch.bfloat16)
    tiles = triton.cdiv(n, bn)
    _lmhead_proj_partial[(tiles + triton.cdiv(npj, bn), triton.cdiv(m, bm), 1)](
        x, w, y, n, wp, hp, npj, m, tiles, k, bm, bn, bk, num_warps=warps, num_stages=stages
    )
    return y, hp


@triton.jit
def _select_lattice_kernel(
    G,
    HP,
    PRED_TAB,
    SUCC_TAB,
    ANCHOR,
    CAND,
    S,
    n_rows,
    multiplier,
    softcap,
    anchor_stride,
    GAMMA: tl.constexpr,
    K: tl.constexpr,
    TP: tl.constexpr,
    R: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    """One program a draft row (request b, slot e): merge rows e and e - 1 of the gathered keys (the arithmetic of
    dflash_candidates._merge_kernel), then score slot e's K x K lattice (_score_edges: predecessors are slot e - 1's
    candidates, the anchor for slot 0) into S [N, K, K] FP32."""
    row = tl.program_id(0)
    b = row // GAMMA
    e = row % GAMMA
    r2 = tl.arange(0, 2)  # 0: this row, 1: the previous slot's row
    c = tl.arange(0, TP * K)  # gathered key, rank-major
    kk = tl.arange(0, K)
    rr = tl.arange(0, R)
    src_row = row - r2
    ok = (r2 == 0) | (e > 0)
    src = G + ((c // K)[None, :] * n_rows + src_row[:, None]) * (2 * K) + (c % K)[None, :]
    lm = ok[:, None] & (c[None, :] >= 0)
    v = tl.load(src, mask=lm, other=float("-inf"))
    ids = tl.load(src + K, mask=lm, other=0.0)
    cand = tl.zeros((2, K), tl.int64)
    unary = tl.zeros((2, K), tl.float32)
    for t in tl.static_range(K):
        m = tl.max(v, axis=1)
        # Ties go to the lowest rank, then the earlier local rank.
        pos = tl.min(tl.where(v == m[:, None], c[None, :], TP * K), axis=1)
        sel = c[None, :] == pos[:, None]
        cid = tl.sum(tl.where(sel, ids, 0.0), axis=1)
        x = m * multiplier
        if SOFTCAP:
            x = libdevice.tanh(x / softcap) * softcap
        cand = tl.where(kk[None, :] == t, cid.to(tl.int64)[:, None], cand)
        unary = tl.where(kk[None, :] == t, x[:, None], unary)
        v = tl.where(sel, float("-inf"), v)
    mine = r2[:, None] == 0
    cand_e = tl.sum(tl.where(mine, cand, 0), axis=0)
    unary_e = tl.sum(tl.where(mine, unary, 0.0), axis=0)
    pred = tl.sum(tl.where(mine, 0, cand), axis=0)
    pred = tl.where(e == 0, tl.load(ANCHOR + b * anchor_stride).to(tl.int64), pred)
    tl.store(CAND + row * K + kk, cand_e)
    h = tl.load(HP + row * R + rr)
    pa = tl.load(PRED_TAB + pred[:, None] * R + rr[None, :])
    prod = (pa.to(tl.float32) * h.to(tl.float32)[None, :]).to(tl.bfloat16)
    sb = tl.load(SUCC_TAB + cand_e[:, None] * R + rr[None, :])
    s = tl.dot(prod, tl.trans(sb))  # [p, c]
    s = s.to(tl.bfloat16).to(tl.float32) + unary_e[None, :]
    tl.store(S + (row * K + kk[:, None]) * K + kk[None, :], s)


def select_walk(
    gathered: torch.Tensor,
    hp: torch.Tensor,
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    anchor_ids: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    uniforms: torch.Tensor,
    *,
    gamma: int,
    k: int,
    multiplier: float,
    softcap,
    tokens_out: torch.Tensor,
    candidates_out: torch.Tensor,
    q_out: torch.Tensor,
    scores_out: torch.Tensor = None,
) -> torch.Tensor:
    """gathered [tp * N, 2k] FP32 (rank-major all-gather of ``topk_packed`` rows, N = bs * gamma), hp [N, R] BF16 ->
    tokens_out int64 [N], candidates_out int64 [bs, gamma, k], q_out FP32 [bs, gamma, k]; returns the lattice scores
    [bs, gamma, k, k] FP32. The walk is the stock ``_selector_walk_kernel``, launched on the caller's buffers."""
    from sglang.kernels.ops.speculative.dflash import _selector_walk_kernel

    n_rows = hp.shape[0]
    bs = n_rows // gamma
    tp = gathered.shape[0] // n_rows
    r = hp.shape[1]
    assert k == triton.next_power_of_2(k) and r == triton.next_power_of_2(r) and tp == triton.next_power_of_2(tp)
    assert gathered.is_contiguous() and gathered.shape[1] == 2 * k and hp.is_contiguous()
    assert pred_table.is_contiguous() and succ_table.is_contiguous() and pred_table.shape[1] == r
    assert uniforms.is_contiguous() and tokens_out.is_contiguous() and candidates_out.is_contiguous()
    assert q_out.is_contiguous()
    scores = scores_out
    if scores is None:
        scores = torch.empty((bs, gamma, k, k), device=hp.device, dtype=torch.float32)
    _select_lattice_kernel[(n_rows,)](
        gathered,
        hp,
        pred_table,
        succ_table,
        anchor_ids,
        candidates_out,
        scores,
        n_rows,
        float(multiplier),
        1.0 if softcap is None else float(softcap),
        anchor_ids.stride(0),
        gamma,
        k,
        tp,
        r,
        softcap is not None,
        num_warps=1,
    )
    _selector_walk_kernel[(bs,)](
        scores,
        candidates_out,
        uniforms,
        temperatures,
        greedy_mask,
        tokens_out,
        q_out,
        slots=gamma,
        top_k=k,
        num_warps=1,
    )
    return scores
