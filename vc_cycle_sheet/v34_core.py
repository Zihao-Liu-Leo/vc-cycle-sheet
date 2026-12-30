#!/usr/bin/env python3
"""V3.4 Core Operators (Strictly Isolated from V3.1 / V3.2 / V3.3).

Implements the four foundational upgrades for `vc-cycle-sheet` V3.4:
1. Exact Roof-Duality `QPBO` (`2N`-node `s-t` min-cut via Numba Dinic blocking flow)
   + `Alpha-Expansion` Multi-Label MRF with an explicit Reject/Abstain state (`label = -1` / `K_ABSTAIN`),
   handling both submodular and non-submodular pairwise interactions with Roof-Duality persistency.
2. Spatially Adaptive Inter-Wrap Spacing Field `d_wrap(u, v)` (`replacing single-scalar d_wrap on multi-turn patches`).
3. 3D Orthotropic Papyrus Fiber-Barcode Tensor (`in-plane structure-tensor orientation + directional strip barcode`).
4. 5-Layer Candidate Foliation Builder `S[-2, -1, 0, +1, +2]` + Multi-Path Bidirectional Loop-Closure Auditor.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
import torch
import torch.nn.functional as F

try:
    import numba as _numba
except Exception:  # pragma: no cover - graceful SciPy C++ fallback when numba is absent or NumPy >= 2.5
    _numba = None


# ---------------------------------------------------------------------------
# 1. Exact `2N`-Node Roof-Duality QPBO (`Numba` Dinic or `SciPy` C++ Dinic) + Alpha-Expansion
# ---------------------------------------------------------------------------


def _dinic_reachable_from_source_impl(
    n_nodes: int,
    src: int,
    sink: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ecap: np.ndarray,
) -> np.ndarray:
    """Compute exact `s-t` min-cut source-side reachability `in_S` (`bool[n_nodes]`) via Dinic's blocking flow."""
    m = len(eu)
    head = np.full(n_nodes, -1, dtype=np.int32)
    to = np.empty(2 * m, dtype=np.int32)
    cap = np.empty(2 * m, dtype=np.int64)
    nxt = np.empty(2 * m, dtype=np.int32)

    ei = 0
    for k in range(m):
        c_int = np.int64(ecap[k])
        if c_int <= 0:
            continue
        u = np.int32(eu[k])
        v = np.int32(ev[k])
        to[ei] = v
        cap[ei] = c_int
        nxt[ei] = head[u]
        head[u] = ei
        ei += 1

        to[ei] = u
        cap[ei] = 0
        nxt[ei] = head[v]
        head[v] = ei
        ei += 1

    level = np.empty(n_nodes, dtype=np.int32)
    queue = np.empty(n_nodes, dtype=np.int32)
    it_ptr = np.empty(n_nodes, dtype=np.int32)
    st_node = np.empty(n_nodes, dtype=np.int32)
    st_edge = np.empty(n_nodes, dtype=np.int32)

    while True:
        # BFS level graph
        for i in range(n_nodes):
            level[i] = -1
        level[src] = 0
        qh = 0
        qt = 0
        queue[qt] = src
        qt += 1
        while qh < qt:
            u = queue[qh]
            qh += 1
            e = head[u]
            while e != -1:
                v = to[e]
                if cap[e] > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    queue[qt] = v
                    qt += 1
                e = nxt[e]

        if level[sink] < 0:
            break

        for i in range(n_nodes):
            it_ptr[i] = head[i]

        # Iterative DFS blocking flow
        while True:
            top = 0
            st_node[0] = src
            pushed = False
            while top >= 0:
                u = st_node[top]
                if u == sink:
                    # Bottleneck along stack path `0..top-1`
                    f_min = np.int64(9223372036854775807)
                    bottleneck_pos = 0
                    for p in range(top):
                        ee = st_edge[p]
                        if cap[ee] < f_min:
                            f_min = cap[ee]
                            bottleneck_pos = p
                    for p in range(top):
                        ee = st_edge[p]
                        cap[ee] -= f_min
                        cap[ee ^ 1] += f_min
                    top = bottleneck_pos
                    pushed = True
                    continue

                e = it_ptr[u]
                advanced = False
                while e != -1:
                    v = to[e]
                    if cap[e] > 0 and level[v] == level[u] + 1:
                        it_ptr[u] = e
                        st_edge[top] = e
                        top += 1
                        st_node[top] = v
                        advanced = True
                        break
                    e = nxt[e]
                    it_ptr[u] = e

                if not advanced:
                    level[u] = -1
                    top -= 1

            if not pushed:
                break

    # Final BFS on residual graph for exact S-side (`in_S[v] == True` -> `z_v = 0`, `False` -> `z_v = 1`)
    in_s = np.zeros(n_nodes, dtype=np.uint8)
    in_s[src] = 1
    qh = 0
    qt = 0
    queue[qt] = src
    qt += 1
    while qh < qt:
        u = queue[qh]
        qh += 1
        e = head[u]
        while e != -1:
            v = to[e]
            if cap[e] > 0 and in_s[v] == 0:
                in_s[v] = 1
                queue[qt] = v
                qt += 1
            e = nxt[e]
    return in_s


_DINIC_JIT = _numba.njit(cache=True)(_dinic_reachable_from_source_impl) if _numba is not None else None


def _dinic_reachable_from_source(
    n_nodes: int,
    src: int,
    sink: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ecap: np.ndarray,
) -> np.ndarray:
    """Exact Dinic `s-t` min-cut reachability using Numba JIT when available, or SciPy C++ `maximum_flow`."""
    if _DINIC_JIT is not None:
        return _DINIC_JIT(n_nodes, src, sink, eu, ev, ecap)
    pos = ecap > 0
    if not np.any(pos):
        in_s = np.zeros(n_nodes, dtype=np.uint8)
        in_s[src] = 1
        return in_s
    cap_vals = np.minimum(ecap[pos].astype(np.int64), np.int64(2_000_000_000))
    cap_csr = sparse.csr_matrix(
        (cap_vals, (eu[pos].astype(np.int32), ev[pos].astype(np.int32))),
        shape=(n_nodes, n_nodes),
        dtype=np.int64,
    )
    res_flow = maximum_flow(cap_csr, int(src), int(sink), method="dinic")
    residual = cap_csr - res_flow.flow
    residual.data = np.where(residual.data > 0, 1, 0)
    residual.eliminate_zeros()
    visited = breadth_first_order(residual, int(src), directed=True, return_predecessors=False)
    in_s = np.zeros(n_nodes, dtype=np.uint8)
    in_s[visited] = 1
    return in_s


def solve_binary_qpbo(
    e0: np.ndarray,
    e1: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    e00: np.ndarray,
    e01: np.ndarray,
    e10: np.ndarray,
    e11: np.ndarray,
    scale_int: float = 1024.0,
) -> Tuple[np.ndarray, int]:
    """Exact Rother-Kolmogorov `2N`-node Roof-Duality Binary QPBO solver.

    Minimizes:
        sum_p E_p(x_p) + sum_(p,q) E_pq(x_p, x_q),   x_p in {0, 1}

    Returns:
        labels: int32[N] where `0` or `1` are persistent Roof-Duality assignments,
                and `-1` denotes the exact Roof-Duality uncertain/half-integral state (`z_p == z_{p_bar}`).
        n_unlabeled: number of half-integral nodes (`labels == -1`).
    """
    n = len(e0)
    if n == 0:
        return np.zeros(0, dtype=np.int32), 0

    u0 = e0.astype(np.float64).copy()
    u1 = e1.astype(np.float64).copy()

    p = edge_u.astype(np.int32)
    q = edge_v.astype(np.int32)
    A = e00.astype(np.float64)
    B = e01.astype(np.float64)
    C = e10.astype(np.float64)
    D = e11.astype(np.float64)

    delta_sub = B + C - A - D
    sub_mask = delta_sub >= 0.0
    sup_mask = ~sub_mask

    # Reparameterize pairwise normal form into unary `u1`
    if np.any(sub_mask):
        np.add.at(u1, p[sub_mask], C[sub_mask] - A[sub_mask])
        np.add.at(u1, q[sub_mask], D[sub_mask] - C[sub_mask])
    if np.any(sup_mask):
        np.add.at(u1, p[sup_mask], C[sup_mask] - A[sup_mask])
        np.add.at(u1, q[sup_mask], B[sup_mask] - A[sup_mask])

    src = 2 * n
    sink = 2 * n + 1
    n_tot = 2 * n + 2

    eu_list: List[np.ndarray] = []
    ev_list: List[np.ndarray] = []
    ec_list: List[np.ndarray] = []

    idx = np.arange(n, dtype=np.int32)
    idx_bar = idx + n
    diff_u = u1 - u0

    pos_u = diff_u > 1e-9
    neg_u = diff_u < -1e-9
    if np.any(pos_u):
        w_half = 0.5 * diff_u[pos_u]
        # `SRC -> p` (paid when z_p = 1) and `p_bar -> SINK` (paid when z_{p_bar} = 0)
        eu_list.extend([np.full(int(pos_u.sum()), src, dtype=np.int32), idx_bar[pos_u]])
        ev_list.extend([idx[pos_u], np.full(int(pos_u.sum()), sink, dtype=np.int32)])
        ec_list.extend([w_half, w_half])
    if np.any(neg_u):
        w_half = 0.5 * (-diff_u[neg_u])
        # `p -> SINK` (paid when z_p = 0) and `SRC -> p_bar` (paid when z_{p_bar} = 1)
        eu_list.extend([idx[neg_u], np.full(int(neg_u.sum()), src, dtype=np.int32)])
        ev_list.extend([np.full(int(neg_u.sum()), sink, dtype=np.int32), idx_bar[neg_u]])
        ec_list.extend([w_half, w_half])

    # Submodular pairwise edges: `p -> q` and `q_bar -> p_bar` with capacity `0.5 * (B + C - A - D)`
    valid_sub = sub_mask & (delta_sub > 1e-9)
    if np.any(valid_sub):
        ps = p[valid_sub]
        qs = q[valid_sub]
        ws = 0.5 * delta_sub[valid_sub]
        eu_list.extend([ps, qs + n])
        ev_list.extend([qs, ps + n])
        ec_list.extend([ws, ws])

    # Supermodular (non-submodular) pairwise edges: `p_bar -> q` and `q_bar -> p` with capacity `0.5 * (A + D - B - C)`
    valid_sup = sup_mask & ((-delta_sub) > 1e-9)
    if np.any(valid_sup):
        pn = p[valid_sup]
        qn = q[valid_sup]
        wn = 0.5 * (-delta_sub[valid_sup])
        eu_list.extend([pn + n, qn + n])
        ev_list.extend([qn, pn])
        ec_list.extend([wn, wn])

    if eu_list:
        eu = np.concatenate(eu_list)
        ev = np.concatenate(ev_list)
        ecap = np.rint(np.concatenate(ec_list) * scale_int).astype(np.int64)
    else:
        eu = np.zeros(0, dtype=np.int32)
        ev = np.zeros(0, dtype=np.int32)
        ecap = np.zeros(0, dtype=np.int64)

    in_s = _dinic_reachable_from_source(n_tot, src, sink, eu, ev, ecap)
    z_p = 1 - in_s[:n].astype(np.int32)       # `in_s == 1 -> z = 0`, `in_s == 0 -> z = 1`
    z_bar = 1 - in_s[n : 2 * n].astype(np.int32)

    out = np.full(n, -1, dtype=np.int32)
    out[(z_p == 0) & (z_bar == 1)] = 0
    out[(z_p == 1) & (z_bar == 0)] = 1
    n_unlab = int((out == -1).sum())
    return out, n_unlab


def solve_foliated_qpbo_alpha_expansion(
    unary_costs: np.ndarray,
    abstain_cost: np.ndarray,
    layer_heights: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_weights: np.ndarray,
    d_wrap_edges: np.ndarray,
    *,
    potts_jump_penalty: float = 2.4,
    slope_quad_weight: float = 1.2,
    abstain_boundary_penalty: float = 0.85,
    pin_mask: Optional[np.ndarray] = None,
    pin_label: int = 2,
    n_cycles: int = 3,
    penalize_index_change: bool = True,
) -> Dict[str, Any]:
    """Multi-Layer (`K` candidate sheets + explicit Abstain state `-1`) `QPBO + Alpha-Expansion` MRF solver.

    Args:
        unary_costs: float32[N, K] unary energy for candidate layers `0..K-1` (e.g. `m in {-2,-1,0,+1,+2}`).
        abstain_cost: float32[N] unary energy for explicit Reject/Abstain state (`label = K`, mapped to `-1`).
        layer_heights: float32[N, K] normal-ray height `u_k(p)` of each candidate layer.
        edge_u, edge_v: int32[E] undirected graph edges across valid grid/mesh nodes.
        edge_weights: float32[E] local edge confidence / fiber-continuity weight.
        d_wrap_edges: float32[E] local inter-wrap spacing along each edge.
        pin_mask: optional bool[N] seed region pinned to `pin_label` (`default m=0 -> index 2`).
    """
    N, K = unary_costs.shape
    K_abs = K  # Explicit abstain label index during expansion (`mapped to -1 at output`)
    K_tot = K + 1

    all_unary = np.concatenate([unary_costs.astype(np.float64), abstain_cost[:, None].astype(np.float64)], axis=1)
    if pin_mask is not None and np.any(pin_mask):
        all_unary[pin_mask, :] += 1e4
        all_unary[pin_mask, pin_label] -= 1e4

    # Initialize from unary argmin across physical layers `0..K-1` (`seed-anchored`)
    cur = np.argmin(unary_costs, axis=1).astype(np.int32)
    if pin_mask is not None and np.any(pin_mask):
        cur[pin_mask] = pin_label

    ew = edge_weights.astype(np.float64)
    dw = np.maximum(d_wrap_edges.astype(np.float64), 3.0)

    def _pair_cost(la: np.ndarray, lb: np.ndarray) -> np.ndarray:
        """Compute physical + topological pairwise energy between label `la` at `edge_u` and `lb` at `edge_v`."""
        both_abs = (la == K_abs) & (lb == K_abs)
        one_abs = (la == K_abs) ^ (lb == K_abs)
        phys = (la < K) & (lb < K)

        cost = np.zeros(len(la), dtype=np.float64)
        if np.any(one_abs):
            cost[one_abs] = abstain_boundary_penalty * ew[one_abs]
        if np.any(both_abs):
            cost[both_abs] = 0.0

        if np.any(phys):
            pu = edge_u[phys]
            pv = edge_v[phys]
            hu = layer_heights[pu, la[phys]]
            hv = layer_heights[pv, lb[phys]]
            dh_norm = np.abs(hu - hv) / dw[phys]
            # Continuous intra-sheet slope energy + truncated jump Potts barrier when crossing `> 0.42 * d_wrap`
            same_idx = la[phys] == lb[phys]
            slope_e = slope_quad_weight * np.minimum(dh_norm * dh_norm, 2.25)
            is_jump = ((~same_idx) | (dh_norm > 0.44)) if penalize_index_change else (dh_norm > 0.42)
            jump_e = np.where(is_jump, potts_jump_penalty * np.minimum(1.8, 0.55 + dh_norm), 0.0)
            cost[phys] = ew[phys] * (slope_e + jump_e)
        return cost

    def _total_energy(lbl: np.ndarray) -> float:
        u_sum = float(all_unary[np.arange(N), lbl].sum())
        p_sum = float(_pair_cost(lbl[edge_u], lbl[edge_v]).sum()) if len(edge_u) > 0 else 0.0
        return u_sum + p_sum

    e_init = _total_energy(cur)
    total_half_integral = 0
    uncertain_nodes = np.zeros(N, dtype=bool)

    # Order: seed sheet `pin_label` first, then adjacent layers, then abstain `K_abs`
    order = [pin_label] + [k for k in range(K) if k != pin_label] + [K_abs]

    for cyc in range(n_cycles):
        changed_any = False
        for alpha in order:
            e0 = all_unary[np.arange(N), cur]
            e1 = all_unary[:, alpha].copy()
            # Keep fixed if already `alpha`
            same_a = cur == alpha
            e1[same_a] = e0[same_a]

            la0 = cur[edge_u]
            lb0 = cur[edge_v]
            alp_arr = np.full(len(edge_u), alpha, dtype=np.int32)

            e00 = _pair_cost(la0, lb0)
            e01 = _pair_cost(la0, alp_arr)
            e10 = _pair_cost(alp_arr, lb0)
            e11 = _pair_cost(alp_arr, alp_arr)

            bits, n_unlab = solve_binary_qpbo(e0, e1, edge_u, edge_v, e00, e01, e10, e11)
            total_half_integral += n_unlab
            if cyc == n_cycles - 1 and n_unlab > 0:
                uncertain_nodes |= (bits == -1)

            # Roof-Duality Persistency Update: apply persistent `bits == 1` moves only if total energy does not increase
            cand = cur.copy()
            take_alpha = bits == 1
            if pin_mask is not None:
                take_alpha &= (~pin_mask) | (alpha == pin_label)
            if np.any(take_alpha):
                cand[take_alpha] = alpha
                if _total_energy(cand) <= _total_energy(cur) + 1e-6:
                    if not np.array_equal(cand, cur):
                        changed_any = True
                    cur = cand
        if not changed_any:
            break

    e_final = _total_energy(cur)
    # Map explicit abstain `K_abs` OR persistent high-cost Roof-Duality uncertain nodes to `-1`
    out_labels = cur.copy()
    out_labels[cur == K_abs] = -1
    # If Roof-Duality flagged half-integral ambiguity AND abstain is nearly as good as current unary, mark `-1`
    if np.any(uncertain_nodes):
        ambig_drop = uncertain_nodes & (abstain_cost <= all_unary[np.arange(N), cur] + 0.35)
        if pin_mask is not None:
            ambig_drop &= ~pin_mask
        out_labels[ambig_drop] = -1

    selected_u = np.zeros(N, dtype=np.float32)
    valid_sel = out_labels >= 0
    if np.any(valid_sel):
        selected_u[valid_sel] = layer_heights[np.where(valid_sel)[0], out_labels[valid_sel]]

    return {
        "labels": out_labels,
        "valid_selected": valid_sel,
        "selected_u": selected_u,
        "energy_init": round(e_init, 3),
        "energy_final": round(e_final, 3),
        "abstain_fraction": round(float((~valid_sel).mean()), 5),
        "qpbo_half_integral_events": int(total_half_integral),
        "uncertain_nodes_count": int(uncertain_nodes.sum()),
    }


# ---------------------------------------------------------------------------
# 2. Spatially Adaptive Inter-Wrap Spacing Field `d_wrap(r, c)`
# ---------------------------------------------------------------------------


def estimate_adaptive_dwrap_field(
    rows_01: np.ndarray,
    valid_mask: np.ndarray,
    *,
    lag_min: int = 10,
    lag_max: int = 25,
    default_vox: float = 14.5,
    smooth_sigma_grid: float = 18.0,
) -> Tuple[np.ndarray, float]:
    """Estimate a smooth spatially varying inter-wrap spacing field `d_wrap_grid` (`shape = valid_mask.shape`).

    Solves the root cause on large multi-turn patches (`e.g. 783k-vertex patches spanning inner to outer wraps`)
    where a single global scalar `d_wrap` caused false wrap-index boundary crossings.
    """
    H, W = valid_mask.shape
    rr, cc = np.nonzero(valid_mask)
    if len(rows_01) == H * W and len(rr) != H * W:
        rows_01 = rows_01[valid_mask.ravel()]
    n_pts = len(rows_01)
    if n_pts < 16 or rows_01.shape[1] <= lag_max + 4:
        return np.full((H, W), default_vox, dtype=np.float32), float(default_vox)

    hp = rows_01.astype(np.float32) - gaussian_filter1d(rows_01.astype(np.float32), sigma=5.5, axis=1)
    lags = np.arange(lag_min - 1, lag_max + 2, dtype=np.int32)
    # Per-node lag autocorrelation `ac_nodes`: [N, L]
    ac_nodes = np.empty((n_pts, len(lags)), dtype=np.float32)
    for k, lg in enumerate(lags):
        ac_nodes[:, k] = np.mean(hp[:, :-lg] * hp[:, lg:], axis=1)

    # Global fallback `d_global`
    ac_mean = ac_nodes.mean(axis=0)
    peaks_g: List[Tuple[float, float]] = []
    for k in range(1, len(lags) - 1):
        lg = int(lags[k])
        if lag_min <= lg <= lag_max and ac_mean[k] > ac_mean[k - 1] and ac_mean[k] >= ac_mean[k + 1] and ac_mean[k] > 0.0:
            peaks_g.append((float(ac_mean[k]), float(lg)))
    d_global = float(max(peaks_g)[1]) if peaks_g else float(default_vox)

    # Spatially smooth each lag channel on the 2D patch grid before picking the local dominant period
    rr, cc = np.nonzero(valid_mask)
    w_grid = valid_mask.astype(np.float32)
    w_den = np.maximum(gaussian_filter(w_grid, sigma=smooth_sigma_grid, mode="nearest"), 1e-5)

    ac_grid = np.empty((len(lags), H, W), dtype=np.float32)
    buf = np.zeros((H, W), dtype=np.float32)
    for k in range(len(lags)):
        buf.fill(0.0)
        buf[rr, cc] = ac_nodes[:, k]
        ac_grid[k] = gaussian_filter(buf, sigma=smooth_sigma_grid, mode="nearest") / w_den

    # Pick local peak in `[lag_min, lag_max]` with parabolic sub-lag interpolation
    inner = ac_grid[1:-1]  # corresponds to `lag_min .. lag_max`
    is_pk = (inner > ac_grid[:-2]) & (inner >= ac_grid[2:]) & (inner > 1e-4)
    pk_score = np.where(is_pk, inner, -1e9)
    best_idx = np.argmax(pk_score, axis=0)  # [H, W] in `0 .. len(lags)-3`
    has_pk = np.any(is_pk, axis=0)

    k_full = best_idx + 1
    iy, ix = np.indices((H, W))
    left = ac_grid[k_full - 1, iy, ix]
    mid = ac_grid[k_full, iy, ix]
    right = ac_grid[k_full + 1, iy, ix]
    denom = left - 2.0 * mid + right
    sub_shift = np.where(denom < -1e-6, np.clip(0.5 * (left - right) / np.minimum(denom, -1e-6), -0.45, 0.45), 0.0)

    d_raw = np.where(has_pk & valid_mask, lags[k_full].astype(np.float32) + sub_shift.astype(np.float32), d_global)
    # Smooth final `d_wrap(r, c)` gently and clamp within physically plausible `+-28%` of `d_global`
    d_num = gaussian_filter(np.where(valid_mask, d_raw, 0.0).astype(np.float32), sigma=max(6.0, 0.5 * smooth_sigma_grid), mode="nearest")
    d_field = np.clip(d_num / w_den, max(float(lag_min), 0.72 * d_global), min(float(lag_max), 1.28 * d_global)).astype(np.float32)
    return d_field, d_global


# ---------------------------------------------------------------------------
# 3. 3D Orthotropic Papyrus Fiber-Barcode Descriptor (GPU PyTorch + NumPy)
# ---------------------------------------------------------------------------


def extract_sheet_fiber_barcode_2d(
    sheet_slab_ct: np.ndarray,
    device: Optional[torch.device] = None,
    patch_win: int = 9,
) -> Dict[str, np.ndarray]:
    """Extract orthotropic Recto/Verso papyrus fiber orientation & strip-barcode features on an unwrapped CT stack.

    Args:
        sheet_slab_ct: float32[K_thick, H, W] thin normal-aligned CT slab (`e.g. K_thick = 5` offsets `[-2,-1,0,+1,+2]`
                       sampled around a candidate sheet surface, where axis 1 is axial `Z` and axis 2 is arc `S`).

    Returns:
        dict with:
          - `theta_rad`: float32[H, W] dominant tangential fiber orientation in `[-pi/2, pi/2]`
          - `coherence`: float32[H, W] structure-tensor anisotropy `(lam1 - lam2) / (lam1 + lam2 + eps)` in `[0, 1]`
          - `recto_h_energy`: float32[H, W] circumferential strip high-pass energy (fibers running along `S`)
          - `verso_v_energy`: float32[H, W] axial strip high-pass energy (fibers running along `Z`)
          - `orth_ratio`: float32[H, W] signed Recto-vs-Verso log-energy ratio `[-1, +1]`
          - `barcode_vec`: float32[8, H, W] L2-normalized multi-scale directional fiber-strip signature
    """
    if sheet_slab_ct.ndim == 2:
        slab = sheet_slab_ct[None, :, :].astype(np.float32)
    else:
        slab = sheet_slab_ct.astype(np.float32)

    K_t, H, W = slab.shape
    dev = device if (device is not None and torch.cuda.is_available()) else torch.device("cpu")

    with torch.no_grad():
        t_slab = torch.from_numpy(slab).to(dev)  # [K_t, H, W]
        # Separate upper/inner (`Recto` side) vs lower/outer (`Verso` side) half-slabs across sheet thickness
        mid = K_t // 2
        if K_t >= 3:
            side_a = t_slab[: mid + 1].mean(dim=0, keepdim=True)[None]   # [1, 1, H, W]
            side_b = t_slab[mid:].mean(dim=0, keepdim=True)[None]        # [1, 1, H, W]
            center = t_slab[mid : mid + 1][None]
        else:
            side_a = center = side_b = t_slab.mean(dim=0, keepdim=True)[None]

        # Local DC/illumination removal (`bandpass for 25..120 um papyrus vascular bundles`)
        def _bandpass(img: torch.Tensor) -> torch.Tensor:
            low = F.avg_pool2d(F.pad(img, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)
            fine = F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            return fine - low

        bp_c = _bandpass(center)
        bp_a = _bandpass(side_a)
        bp_b = _bandpass(side_b)

        # Tangential gradients `(gz along axis H, gs along axis W)`
        kz = torch.tensor([[[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]], device=dev) / 8.0
        ks = kz.transpose(-1, -2)

        gz = F.conv2d(F.pad(bp_c, (1, 1, 1, 1), mode="replicate"), kz)
        gs = F.conv2d(F.pad(bp_c, (1, 1, 1, 1), mode="replicate"), ks)

        pad_w = patch_win // 2
        j_zz = F.avg_pool2d(F.pad(gz * gz, (pad_w, pad_w, pad_w, pad_w), mode="replicate"), patch_win, stride=1)
        j_ss = F.avg_pool2d(F.pad(gs * gs, (pad_w, pad_w, pad_w, pad_w), mode="replicate"), patch_win, stride=1)
        j_zs = F.avg_pool2d(F.pad(gz * gs, (pad_w, pad_w, pad_w, pad_w), mode="replicate"), patch_win, stride=1)

        # Fiber tangent is orthogonal to intensity gradient: `theta_fiber = 0.5 * atan2(2 * j_zs, j_zz - j_ss) + pi/2`
        trace = j_zz + j_ss + 1e-6
        rad = torch.sqrt((j_zz - j_ss) ** 2 + 4.0 * j_zs * j_zs + 1e-12)
        coherence = torch.clamp(rad / trace, 0.0, 1.0)[0, 0]
        theta_grad = 0.5 * torch.atan2(2.0 * j_zs, j_zz - j_ss + 1e-9)[0, 0]
        theta_fib = ((theta_grad + 0.5 * math.pi + 0.5 * math.pi) % math.pi) - 0.5 * math.pi

        # Directional elongated strip pooling (`1x9` along S for H-fibers, `9x1` along Z for V-fibers)
        # H-fibers are coherent along W (`1x9` smooth) and oscillate across H!
        h_strip_a = F.avg_pool2d(F.pad(bp_a, (4, 4, 0, 0), mode="replicate"), kernel_size=(1, 9), stride=1)
        v_strip_b = F.avg_pool2d(F.pad(bp_b, (0, 0, 4, 4), mode="replicate"), kernel_size=(9, 1), stride=1)
        h_strip_c = F.avg_pool2d(F.pad(bp_c, (6, 6, 0, 0), mode="replicate"), kernel_size=(1, 13), stride=1)
        v_strip_c = F.avg_pool2d(F.pad(bp_c, (0, 0, 6, 6), mode="replicate"), kernel_size=(13, 1), stride=1)

        eh = F.avg_pool2d(F.pad(h_strip_c.abs(), (pad_w, pad_w, pad_w, pad_w), mode="replicate"), patch_win, stride=1)[0, 0]
        ev = F.avg_pool2d(F.pad(v_strip_c.abs(), (pad_w, pad_w, pad_w, pad_w), mode="replicate"), patch_win, stride=1)[0, 0]
        orth_ratio = (eh - ev) / (eh + ev + 1e-4)

        # 8-channel locally shift-tolerant + phase-sensitive orthotropic fiber descriptor
        desc = torch.stack(
            [
                torch.cos(2.0 * theta_fib) * coherence,
                torch.sin(2.0 * theta_fib) * coherence,
                orth_ratio,
                coherence,
                torch.tanh(h_strip_a[0, 0] / (eh + 0.5)),
                torch.tanh(v_strip_b[0, 0] / (ev + 0.5)),
                torch.tanh(h_strip_c[0, 0] / (eh + 0.5)),
                torch.tanh(v_strip_c[0, 0] / (ev + 0.5)),
            ],
            dim=0,
        )
        desc = desc / torch.clamp(torch.linalg.vector_norm(desc, dim=0, keepdim=True), min=1e-5)

    return {
        "theta_rad": theta_fib.cpu().numpy().astype(np.float32),
        "coherence": coherence.cpu().numpy().astype(np.float32),
        "recto_h_energy": eh.cpu().numpy().astype(np.float32),
        "verso_v_energy": ev.cpu().numpy().astype(np.float32),
        "orth_ratio": orth_ratio.cpu().numpy().astype(np.float32),
        "barcode_vec": desc.cpu().numpy().astype(np.float32),
    }


def extract_patch_1d_strip_barcode(patch_slab_ct: np.ndarray) -> np.ndarray:
    """Compute a 48-D papyrus patch descriptor combining:
    1) Recto/Verso 1D transverse strip autocorrelation spectra (`lags 1..16` across H and across W),
    2) Upper-vs-lower lamina orthogonality & orientation moments,
    3) Sheet thickness contrast signature.
    """
    if patch_slab_ct.ndim == 2:
        slab = patch_slab_ct[None].astype(np.float32)
    else:
        slab = patch_slab_ct.astype(np.float32)
    K, H, W = slab.shape
    mid = K // 2
    img_top = slab[: mid + 1].mean(axis=0)
    img_bot = slab[mid:].mean(axis=0)
    img_mid = slab[mid]

    # Remove low-frequency shading
    hp_top = img_top - gaussian_filter(img_top, sigma=4.0)
    hp_bot = img_bot - gaussian_filter(img_bot, sigma=4.0)
    hp_mid = img_mid - gaussian_filter(img_mid, sigma=4.0)

    # Project along fiber axes to obtain 1D vascular-bundle strip profiles!
    # Horizontal strips (constant row, varying across rows): average along W (`axis=1`)
    prof_rows_top = hp_top.mean(axis=1)
    prof_cols_bot = hp_bot.mean(axis=0)
    prof_rows_mid = hp_mid.mean(axis=1)
    prof_cols_mid = hp_mid.mean(axis=0)

    def _norm_1d(v: np.ndarray) -> np.ndarray:
        v = v - float(v.mean())
        return v / max(float(np.std(v)), 1e-4)

    pr_t = _norm_1d(prof_rows_top)
    pc_b = _norm_1d(prof_cols_bot)
    pr_m = _norm_1d(prof_rows_mid)
    pc_m = _norm_1d(prof_cols_mid)

    # 12-lag autocorrelation along rows & cols (`captures individual papyrus vascular bundle spacing ~80-220 um!`)
    max_lg = min(12, max(2, min(H, W) // 3))
    ac_r = np.zeros(12, dtype=np.float32)
    ac_c = np.zeros(12, dtype=np.float32)
    for k in range(1, max_lg + 1):
        ac_r[k - 1] = float(np.mean(pr_m[:-k] * pr_m[k:]))
        ac_c[k - 1] = float(np.mean(pc_m[:-k] * pc_m[k:]))

    # Resample normalized 1D strip profiles to fixed 10-bin local phase signature (for contiguous/gap-bridging along same fiber!)
    xs_r = np.linspace(0, len(pr_t) - 1, 10)
    xs_c = np.linspace(0, len(pc_b) - 1, 10)
    sig_r = np.interp(xs_r, np.arange(len(pr_t)), pr_t).astype(np.float32)
    sig_c = np.interp(xs_c, np.arange(len(pc_b)), pc_b).astype(np.float32)

    # Structure tensor orientation & top/bottom Recto-Verso orthogonality
    gz, gs = np.gradient(hp_mid)
    jzz = float(np.mean(gz * gz))
    jss = float(np.mean(gs * gs))
    jzs = float(np.mean(gz * gs))
    tr = jzz + jss + 1e-6
    coh = math.sqrt((jzz - jss) ** 2 + 4.0 * jzs * jzs) / tr
    ang2_c = (jzz - jss) / tr
    ang2_s = (2.0 * jzs) / tr

    stats = np.array(
        [
            coh,
            ang2_c,
            ang2_s,
            float(np.std(prof_rows_top)) / (float(np.std(prof_cols_bot)) + 1e-3),
        ],
        dtype=np.float32,
    )
    vec = np.concatenate([ac_r, ac_c, 0.65 * sig_r, 0.65 * sig_c, stats], axis=0)
    nrm = max(float(np.linalg.norm(vec)), 1e-5)
    return (vec / nrm).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. 5-Layer Candidate Foliation Builder `S[-2..+2]` & Multi-Path Loop Audit
# ---------------------------------------------------------------------------


def build_5layer_foliation_from_slab(
    ct_slab: np.ndarray,
    rp_slab: np.ndarray,
    seed_zrs: Tuple[int, float, int],
    *,
    d_wrap_nom: float,
    device: Optional[torch.device] = None,
    block_stride: int = 8,
    use_fiber_potential: bool = True,
    lambda_fiber: float = 0.65,
) -> Dict[str, Any]:
    """Construct a 5-Layer Candidate Foliation `S_m(z, s)` (`m in {-2, -1, 0, +1, +2}`) on `(Nz, Hr, Ns)`
    and solve discrete layer selection via Exact Roof-Duality `QPBO + Alpha-Expansion` (with explicit Abstain state).

    Returns coarse & interpolated full-res selected sheet `u_foliated(z, s)` + `valid_foliated(z, s)` + diagnostics.
    """
    Nz, Hr, Ns = rp_slab.shape
    zs, u_seed, ss = seed_zrs
    dev = device if (device is not None and torch.cuda.is_available()) else torch.device("cpu")

    # Coarse MRF grid `(Hc, Wc)` (`stride 8` -> e.g. `128 x 220` = `28k` nodes -> solved in <0.15s!)
    z_idx = np.unique(np.clip(np.append(np.arange(0, Nz, block_stride), [zs, Nz - 1]), 0, Nz - 1))
    s_idx = np.unique(np.clip(np.append(np.arange(0, Ns, block_stride), [ss, Ns - 1]), 0, Ns - 1))
    iz_c = int(np.argmin(np.abs(z_idx - zs)))
    is_c = int(np.argmin(np.abs(s_idx - ss)))
    Hc, Wc = len(z_idx), len(s_idx)

    # Smooth `rp_slab` gently laterally (`sigma=(1.2, 0.5, 1.2)`) for noise-free crest localization
    rp_sm = gaussian_filter(rp_slab.astype(np.float32), sigma=(1.2, 0.5, 1.2))
    rp_sub = rp_sm[np.ix_(z_idx, np.arange(Hr), s_idx)]          # [Hc, Hr, Wc]
    ct_sub = ct_slab[np.ix_(z_idx, np.arange(Hr), s_idx)]        # [Hc, Hr, Wc]

    # Spatially adaptive local `d_wrap(z_c, s_c)` on `(Hc, Wc)`
    rows_c = np.transpose(rp_sub, (0, 2, 1)).reshape(Hc * Wc, Hr)
    fg_c = (rp_sub.max(axis=1) > 0.14) & (np.percentile(ct_sub, 85.0, axis=1) > 10.0)
    l_min = max(5, int(round(0.65 * d_wrap_nom)))
    l_max = min(Hr // 2 - 2, max(l_min + 3, int(round(1.45 * d_wrap_nom))))
    dwrap_c, dwrap_g = estimate_adaptive_dwrap_field(
        rows_c,
        fg_c if np.any(fg_c) else np.ones((Hc, Wc), dtype=bool),
        lag_min=l_min,
        lag_max=l_max,
        default_vox=d_wrap_nom,
        smooth_sigma_grid=10.0,
    )

    # Multi-period Gabor phase integration on `(Hc, Wc)` anchored at `(iz_c, is_c)` -> base foliation center `u_phase(z, s)`
    offsets = np.arange(Hr, dtype=np.float32) - float(u_seed)
    periods = np.geomspace(max(4.5, 0.68 * dwrap_g), min(float(Hr) * 0.75, 1.55 * dwrap_g), 9).astype(np.float32)
    w_env = np.exp(-0.5 * (offsets / max(10.0, 1.6 * dwrap_g)) ** 2).astype(np.float32)
    basis = np.exp(2j * np.pi * offsets[:, None] / periods[None, :])
    basis = ((basis - np.average(basis, weights=w_env, axis=0)) * w_env[:, None] / math.sqrt(float((w_env * w_env).sum()))).astype(np.complex64)
    wv_c = (rows_c - rows_c.mean(axis=1, keepdims=True)).astype(np.float32) @ basis  # [Hc*Wc, P]

    # Build 4-connected + diagonal + 2-hop graph on `(Hc, Wc)` for curl-free phase integration
    nid = np.arange(Hc * Wc, dtype=np.int32).reshape(Hc, Wc)
    a_all: List[np.ndarray] = []
    b_all: List[np.ndarray] = []
    for dz, ds in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)):
        r0 = slice(0, Hc - dz)
        r1 = slice(dz, Hc)
        if ds >= 0:
            c0, c1 = slice(0, Wc - ds), slice(ds, Wc)
        else:
            c0, c1 = slice(-ds, Wc), slice(0, Wc + ds)
        if (Hc - dz) > 0 and (Wc - abs(ds)) > 0:
            a_all.append(nid[r0, c0].ravel())
            b_all.append(nid[r1, c1].ravel())
    ea = np.concatenate(a_all)
    eb = np.concatenate(b_all)

    shifts = np.arange(-0.65 * dwrap_g, 0.65 * dwrap_g + 0.12, 0.25, dtype=np.float32)
    turn = np.exp(-2j * np.pi * shifts[None, :] / periods[:, None]).astype(np.complex64)
    cross = wv_c[eb] * wv_c[ea].conj()
    en = np.maximum(np.abs(wv_c[ea]) ** 2, np.abs(wv_c[eb]) ** 2).sum(axis=1) + 1e-6
    match = (cross @ turn).real
    best = np.argmax(match, axis=1)
    step_e = shifts[best]
    coh_e = np.clip(np.maximum(match[np.arange(len(ea)), best], 0.0) / en, 0.0, 1.0)
    wt_e = 0.005 + (coh_e ** 3) * fg_c.ravel()[ea].astype(np.float32) * fg_c.ravel()[eb].astype(np.float32)

    # IRLS curl-free integration pinned at `(iz_c, is_c)` -> `u_phase`
    from scipy import sparse
    from scipy.sparse.linalg import splu

    n_nodes = Hc * Wc
    seed_node = int(nid[iz_c, is_c])
    pin_w = np.zeros(n_nodes, dtype=np.float64)
    pin_w[seed_node] = 1e4
    links = np.arange(len(ea), dtype=np.int32)
    diff_m = sparse.csr_matrix(
        (np.tile([-1.0, 1.0], len(ea)), (np.repeat(links, 2), np.stack([ea, eb], axis=-1).ravel())),
        shape=(len(ea), n_nodes),
    )
    trust = wt_e.astype(np.float64)
    du_sol = np.zeros(n_nodes, dtype=np.float64)
    tol_s = max(0.35, 0.06 * dwrap_g)
    for _ in range(6):
        wm = diff_m.T @ sparse.diags(trust)
        sys_m = (wm @ diff_m + sparse.diags(1e-5 + pin_w)).tocsc()
        du_sol = splu(sys_m, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0, options=dict(SymmetricMode=True)).solve(
            wm @ step_e.astype(np.float64)
        )
        err_e = step_e.astype(np.float64) - (du_sol[eb] - du_sol[ea])
        trust = wt_e.astype(np.float64) / np.sqrt(1.0 + (err_e / tol_s) ** 2)

    u_phase = (float(u_seed) + du_sol.reshape(Hc, Wc)).astype(np.float32)
    u_phase = np.clip(u_phase, 2.0, float(Hr - 3))

    # Multi-Path Bidirectional Cycle Residual on `(Hc, Wc)`:
    # Forward (`from seed`) vs Reverse (`pinned at 4 quadrant anchors back to seed`)
    quad_pts = [
        (max(0, iz_c // 2), max(0, is_c // 2)),
        (max(0, iz_c // 2), min(Wc - 1, (is_c + Wc - 1) // 2)),
        (min(Hc - 1, (iz_c + Hc - 1) // 2), max(0, is_c // 2)),
        (min(Hc - 1, (iz_c + Hc - 1) // 2), min(Wc - 1, (is_c + Wc - 1) // 2)),
    ]
    rev_preds = []
    for qz, qs in quad_pts:
        qn = int(nid[qz, qs])
        if qn == seed_node or not fg_c[qz, qs]:
            continue
        pw_q = np.zeros(n_nodes, dtype=np.float64)
        pw_q[qn] = 1e4
        wm_q = diff_m.T @ sparse.diags(trust)
        sol_q = splu((wm_q @ diff_m + sparse.diags(1e-5 + pw_q)).tocsc()).solve(wm_q @ step_e.astype(np.float64))
        # Shift so `qn` matches `du_sol[qn]` and measure disagreement everywhere including seed!
        sol_q = sol_q + (du_sol[qn] - sol_q[qn])
        rev_preds.append(sol_q.reshape(Hc, Wc))
    if rev_preds:
        rev_stack = np.stack(rev_preds, axis=0)
        multipath_spread_c = np.std(rev_stack, axis=0).astype(np.float32)
        bwd_err_c = np.abs(np.median(rev_stack, axis=0) - du_sol.reshape(Hc, Wc)).astype(np.float32)
    else:
        multipath_spread_c = np.zeros((Hc, Wc), dtype=np.float32)
        bwd_err_c = np.zeros((Hc, Wc), dtype=np.float32)

    # Construct the 5 Candidate Foliation Layers `m in {-2, -1, 0, +1, +2}` around `u_phase(z, s)`!
    m_vals = np.array([-2, -1, 0, 1, 2], dtype=np.int32)
    K_lay = len(m_vals)
    layer_u = np.empty((Hc, Wc, K_lay), dtype=np.float32)
    layer_rp = np.empty((Hc, Wc, K_lay), dtype=np.float32)
    layer_trough = np.empty((Hc, Wc, K_lay), dtype=np.float32)
    layer_inbounds = np.ones((Hc, Wc, K_lay), dtype=bool)

    r_grid = np.arange(Hr, dtype=np.float32)[None, :, None]  # [1, Hr, 1]
    for ki, m_off in enumerate(m_vals):
        u_nom = u_phase + float(m_off) * dwrap_c  # [Hc, Wc]
        in_b = (u_nom >= 2.0) & (u_nom <= float(Hr - 3))
        layer_inbounds[:, :, ki] = in_b
        u_clamped = np.clip(u_nom, 2.0, float(Hr - 3))
        # Snap within `+-0.38 * d_wrap` to local `surface_m7` crest using Gaussian-windowed argmax + parabolic sub-voxel peak
        win_sig = np.maximum(1.8, 0.24 * dwrap_c)[:, None, :]
        dist_r = r_grid - u_clamped[:, None, :]
        score_r = rp_sub * np.exp(-0.5 * (dist_r / win_sig) ** 2)
        score_r = np.where(np.abs(dist_r) <= 0.42 * dwrap_c[:, None, :], score_r, -1.0)
        u_pk = np.argmax(score_r, axis=1)  # [Hc, Wc]
        u_pk_c = np.clip(u_pk, 1, Hr - 2)
        iz_g, is_g = np.indices((Hc, Wc))
        pm = rp_sub[iz_g, u_pk_c - 1, is_g]
        p0 = rp_sub[iz_g, u_pk_c, is_g]
        pp = rp_sub[iz_g, u_pk_c + 1, is_g]
        den = pm - 2.0 * p0 + pp
        sub_u = np.where(den < -1e-5, np.clip(0.5 * (pm - pp) / np.minimum(den, -1e-5), -0.45, 0.45), 0.0)
        u_snapped = np.clip(u_pk_c.astype(np.float32) + sub_u.astype(np.float32), 1.5, float(Hr - 2.5))
        layer_u[:, :, ki] = u_snapped
        layer_rp[:, :, ki] = p0

        # Measure inter-lamina gap contrast (`p0 - min(halfway troughs at +-0.5*d_wrap)`)
        u_up = np.clip(np.rint(u_snapped + 0.5 * dwrap_c).astype(np.int32), 0, Hr - 1)
        u_dn = np.clip(np.rint(u_snapped - 0.5 * dwrap_c).astype(np.int32), 0, Hr - 1)
        layer_trough[:, :, ki] = np.maximum(0.0, p0 - 0.5 * (rp_sub[iz_g, u_up, is_g] + rp_sub[iz_g, u_dn, is_g]))

    # Extract 3D Orthotropic Papyrus Fiber-Barcode descriptors for each of the 5 candidate layers!
    fiber_vecs = np.zeros((K_lay, 8, Hc, Wc), dtype=np.float32)
    if use_fiber_potential:
        iz_g, is_g = np.indices((Hc, Wc))
        for ki in range(K_lay):
            # Sample 5 thin offsets `[-2, -1, 0, +1, +2]` around `layer_u[:, :, ki]`
            slab_k = np.empty((5, Hc, Wc), dtype=np.float32)
            u_base_k = layer_u[:, :, ki]
            for ti, dt in enumerate((-1.6, -0.8, 0.0, 0.8, 1.6)):
                uf = np.clip(u_base_k + dt, 0.0, float(Hr - 1.001))
                ui = uf.astype(np.int32)
                fr = (uf - ui).astype(np.float32)
                slab_k[ti] = (1.0 - fr) * ct_sub[iz_g, ui, is_g] + fr * ct_sub[iz_g, ui + 1, is_g]
            fb_k = extract_sheet_fiber_barcode_2d(slab_k, device=dev, patch_win=7)
            fiber_vecs[ki] = fb_k["barcode_vec"]

    # Seed reference fiber signature (`at m=0 -> ki=2 around (iz_c, is_c)`)
    z0_s, z1_s = max(0, iz_c - 3), min(Hc, iz_c + 4)
    s0_s, s1_s = max(0, is_c - 3), min(Wc, is_c + 4)
    seed_fvec = fiber_vecs[2, :, z0_s:z1_s, s0_s:s1_s].mean(axis=(1, 2))
    seed_fvec /= max(float(np.linalg.norm(seed_fvec)), 1e-5)

    # Unary costs `[Hc*Wc, 5]` (`lower is better`)
    unary = np.zeros((Hc, Wc, K_lay), dtype=np.float32)
    # Soft phase anchor around `m=0` (`ki=2`) modulated by multi-path loop consistency!
    loop_conf = np.exp(-((bwd_err_c + multipath_spread_c) / np.maximum(0.30 * dwrap_c, 1.5)) ** 2).astype(np.float32)
    for ki, m_off in enumerate(m_vals):
        # 1. Crest lock + inter-lamina trough sharpness
        e_crest = 1.65 * (1.0 - np.clip(layer_rp[:, :, ki], 0.0, 1.0)) + 0.55 * (0.35 - np.clip(layer_trough[:, :, ki], 0.0, 0.5))
        # 2. Curl-free phase tracking prior (`strong where bidirectional multi-path loop closes cleanly; relaxed where ambiguous`)
        e_phase = (0.28 + 0.62 * loop_conf) * (float(abs(m_off)) ** 1.35)
        # 3. Out-of-slab penalty
        e_oob = np.where(layer_inbounds[:, :, ki], 0.0, 12.0).astype(np.float32)
        # 4. Papyrus fiber-regime consistency (`Recto/Verso orientation + local fiber coherence`)
        if use_fiber_potential:
            sim_seed = np.tensordot(seed_fvec, fiber_vecs[ki], axes=([0], [0]))  # [Hc, Wc] in `[-1, 1]`
            # Weight ONLY by local fiber coherence (`channel 3`) so isotropic/low-SNR regions never hallucinate!
            coh_k = np.clip(fiber_vecs[ki, 3], 0.0, 1.0)
            e_fib = lambda_fiber * coh_k * (0.45 * (1.0 - sim_seed))
        else:
            e_fib = 0.0
        unary[:, :, ki] = e_crest + e_phase + e_oob + e_fib

    # Explicit Reject / Abstain state unary cost `abstain_cost` (`wins ONLY in genuine tears, scroll exterior, or severe loop blow-up`)
    max_rp = layer_rp.max(axis=2)
    ct_hi = np.percentile(ct_sub, 80.0, axis=1)
    abstain_c = np.full((Hc, Wc), 6.50, dtype=np.float32)
    # Lower abstain cost (`encourage clean abstention`) ONLY in genuine holes/tears (`max_rp < 0.14` or `ct_hi < 9`) or severe loop conflict + dead ridge
    abstain_c = np.where((max_rp < 0.14) | (ct_hi < 9.0), 0.45, abstain_c)
    abstain_c = np.where((bwd_err_c > 0.65 * dwrap_c) & (max_rp < 0.22), 0.85, abstain_c)

    # 4-connected + diagonal MRF edges on `(Hc, Wc)` with fiber-continuity-modulated weights
    eu_m: List[np.ndarray] = []
    ev_m: List[np.ndarray] = []
    ew_m: List[np.ndarray] = []
    dw_m: List[np.ndarray] = []
    for dz, ds, base_w in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 0.65), (1, -1, 0.65)):
        r0, r1 = slice(0, Hc - dz), slice(dz, Hc)
        c0 = slice(0, Wc - ds) if ds >= 0 else slice(-ds, Wc)
        c1 = slice(ds, Wc) if ds >= 0 else slice(0, Wc + ds)
        u_i = nid[r0, c0].ravel()
        v_i = nid[r1, c1].ravel()
        dw_i = 0.5 * (dwrap_c[r0, c0].ravel() + dwrap_c[r1, c1].ravel())
        w_i = np.full(len(u_i), base_w, dtype=np.float32)
        if use_fiber_potential:
            # Boost coupling along the dominant papyrus fiber axis (`bridging micro-tears along fibers!`)
            f0 = fiber_vecs[2, :, r0, c0].reshape(8, -1)
            f1 = fiber_vecs[2, :, r1, c1].reshape(8, -1)
            f_sim = np.clip((f0 * f1).sum(axis=0), 0.0, 1.0)
            w_i = w_i * (0.80 + 0.55 * f_sim)
        eu_m.append(u_i)
        ev_m.append(v_i)
        ew_m.append(w_i)
        dw_m.append(dw_i)

    pin_m = np.zeros((Hc, Wc), dtype=bool)
    pin_m[max(0, iz_c - 1) : min(Hc, iz_c + 2), max(0, is_c - 1) : min(Wc, is_c + 2)] = True

    mrf_res = solve_foliated_qpbo_alpha_expansion(
        unary_costs=unary.reshape(Hc * Wc, K_lay),
        abstain_cost=abstain_c.reshape(Hc * Wc),
        layer_heights=layer_u.reshape(Hc * Wc, K_lay),
        edge_u=np.concatenate(eu_m),
        edge_v=np.concatenate(ev_m),
        edge_weights=np.concatenate(ew_m),
        d_wrap_edges=np.concatenate(dw_m),
        potts_jump_penalty=2.55,
        slope_quad_weight=1.35,
        abstain_boundary_penalty=0.80,
        pin_mask=pin_m.ravel(),
        pin_label=2,
        n_cycles=4,
    )

    lbl_c = mrf_res["labels"].reshape(Hc, Wc)
    val_c = mrf_res["valid_selected"].reshape(Hc, Wc)
    u_sel_c = mrf_res["selected_u"].reshape(Hc, Wc)

    # Fill abstained pockets smoothly ONLY for continuous heightfield coordinate interpolation (`mask remains abstained!`)
    if not np.all(val_c) and np.any(val_c):
        _, nn_idx = distance_transform_edt(~val_c, return_indices=True)
        u_fill_c = u_sel_c[nn_idx[0], nn_idx[1]].astype(np.float32)
    else:
        u_fill_c = u_sel_c.copy()

    # Bilinear upsample `u_fill_c`, `dwrap_c`, `bwd_err_c` onto full `(Nz, Ns)` solver grid
    from scipy.interpolate import RegularGridInterpolator

    pts_full_z = np.arange(Nz, dtype=np.float32)
    pts_full_s = np.arange(Ns, dtype=np.float32)
    gz_f, gs_f = np.meshgrid(pts_full_z, pts_full_s, indexing="ij")
    q_pts = np.stack([gz_f.ravel(), gs_f.ravel()], axis=-1)

    u_init_full = RegularGridInterpolator((z_idx.astype(np.float32), s_idx.astype(np.float32)), u_fill_c, bounds_error=False, fill_value=None)(q_pts).reshape(Nz, Ns).astype(np.float32)
    dwrap_full = RegularGridInterpolator((z_idx.astype(np.float32), s_idx.astype(np.float32)), dwrap_c, bounds_error=False, fill_value=None)(q_pts).reshape(Nz, Ns).astype(np.float32)
    bwd_full = RegularGridInterpolator((z_idx.astype(np.float32), s_idx.astype(np.float32)), bwd_err_c + multipath_spread_c, bounds_error=False, fill_value=None)(q_pts).reshape(Nz, Ns).astype(np.float32)
    val_prob_full = RegularGridInterpolator((z_idx.astype(np.float32), s_idx.astype(np.float32)), val_c.astype(np.float32), bounds_error=False, fill_value=0.0)(q_pts).reshape(Nz, Ns)
    val_full = val_prob_full >= 0.5

    # Coupled 2D Continuous Variational Sub-Voxel Refinement (`locked within +-0.38 * d_wrap(z, s)` of QPBO selected layer!)
    u_ref = refine_2d_variational_within_foliation(
        rp_slab=rp_slab,
        u_foliated=u_init_full,
        dwrap_field=dwrap_full,
        seed_zrs=seed_zrs,
        device=dev,
        opt_steps=65,
        lr=0.10,
    )

    return {
        "u_refined": u_ref,
        "u_coarse_init": u_init_full,
        "valid_mrf_full": val_full,
        "dwrap_full": dwrap_full,
        "dwrap_global": float(dwrap_g),
        "bwd_cycle_err_full": bwd_full,
        "coarse_labels": lbl_c,
        "mrf_stats": mrf_res,
    }


def refine_2d_variational_within_foliation(
    rp_slab: np.ndarray,
    u_foliated: np.ndarray,
    dwrap_field: np.ndarray,
    seed_zrs: Tuple[int, float, int],
    *,
    device: torch.device,
    opt_steps: int = 65,
    lr: float = 0.10,
) -> np.ndarray:
    """Continuous 2D Coupled Variational Sub-Voxel Refinement locked within `+-0.38 * d_wrap(z, s)` of the QPBO sheet."""
    Nz, Hr, Ns = rp_slab.shape
    zs, u_seed, ss = seed_zrs

    rp_t = torch.from_numpy(rp_slab.astype(np.float32))[None, None].to(device)  # [1, 1, Nz, Hr, Ns]
    u0_t = torch.from_numpy(u_foliated.astype(np.float32)).to(device)
    dw_t = torch.from_numpy(np.maximum(dwrap_field.astype(np.float32), 4.0)).to(device)

    delta = torch.zeros((Nz, Ns), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    z_lin = torch.linspace(-1.0, 1.0, Nz, device=device)[:, None].expand(Nz, Ns)
    s_lin = torch.linspace(-1.0, 1.0, Ns, device=device)[None, :].expand(Nz, Ns)
    max_dev = 0.36 * dw_t

    for _ in range(opt_steps):
        opt.zero_grad()
        d_clamped = max_dev * torch.tanh(delta / torch.clamp(max_dev, min=1.0))
        u_cur = torch.clamp(u0_t + d_clamped, 1.0, float(Hr - 2))
        r_norm = 2.0 * (u_cur / float(max(1, Hr - 1))) - 1.0
        # `grid_sample` on `[1, 1, D=Nz, H=Hr, W=Ns]` takes `(x=W_norm, y=H_norm, z=D_norm)`
        grid = torch.stack([s_lin, r_norm, z_lin], dim=-1)[None, :, None, :, :]  # [1, Nz, 1, Ns, 3]
        rp_val = F.grid_sample(rp_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, :, 0, :]

        # Maximize `surface_m7` ridge lock + thin-plate membrane smoothness + trust-region proximity to foliated layer
        dz1 = u_cur[1:, :] - u_cur[:-1, :]
        ds1 = u_cur[:, 1:] - u_cur[:, :-1]
        dz2 = u_cur[2:, :] - 2.0 * u_cur[1:-1, :] + u_cur[:-2, :]
        ds2 = u_cur[:, 2:] - 2.0 * u_cur[:, 1:-1] + u_cur[:, :-2]

        loss = (
            -1.8 * rp_val.mean()
            + 0.08 * (torch.sqrt(dz1 * dz1 + 0.04).mean() + torch.sqrt(ds1 * ds1 + 0.04).mean())
            + 0.20 * ((dz2 * dz2).mean() + (ds2 * ds2).mean())
            + 0.06 * ((d_clamped / dw_t) ** 2).mean()
            + 5.0 * ((u_cur[zs, ss] - float(u_seed)) ** 2)
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        d_clamped = max_dev * torch.tanh(delta / torch.clamp(max_dev, min=1.0))
        u_out = torch.clamp(u0_t + d_clamped, 1.0, float(Hr - 2))
        u_out[zs, ss] = float(u_seed)
    return u_out.detach().cpu().numpy().astype(np.float32)
