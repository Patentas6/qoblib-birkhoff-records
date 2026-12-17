"""Parallel Degree-Chain Rollout-Scored Pilot + Resonant Plateau-LNS solver for QOBLIB 03-birkhoff.

Strictly reads blind matrices from birkhoff/blind_instances/ (no generator fields).
Uses exact integer arithmetic for matrix updates and reconstruction verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BLIND_DIR = os.path.join(BASE_DIR, "blind_instances")
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")
SOTA_PATH = os.path.join(BASE_DIR, "sota_table.json")
SUMMARY_PATH = os.path.join(BASE_DIR, "solver_summary.json")

# (mode, c_deg, deg_pow, c_2w, c_half, c_3w, c_qtr, mod_ratio)
PROFILES: list[tuple[str, float, float, float, float, float, float, int]] = [
    ("dlog", 1.0, 2.0, 1.0, 0.5, 0.3, 0.1, 0),
    ("dlog", 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0),
    ("dlog", 5.0, 2.0, 2.0, 1.0, 0.5, 0.2, 0),
    ("dlog", 1.0, 3.0, 1.0, 0.5, 0.0, 0.0, 0),
    ("dlog", 0.5, 2.0, 3.0, 1.5, 0.8, 0.3, 16),
    ("dlog", 10.0, 2.0, 1.5, 0.8, 0.4, 0.0, 0),
    ("logrem", 10.0, 2.0, 80.0, 40.0, 0.0, 0.0, 0),
    ("logrem", 10.0, 2.0, 80.0, 40.0, 30.0, 10.0, 0),
    ("logrem", 20.0, 2.0, 150.0, 80.0, 50.0, 20.0, 16),
    ("logrem", 5.0, 2.5, 40.0, 20.0, 10.0, 0.0, 0),
    ("hybrid", 3.0, 2.0, 10.0, 5.0, 2.0, 0.5, 0),
    ("hybrid", 1.0, 2.5, 5.0, 2.5, 1.0, 0.0, 16),
    ("hybrid", 8.0, 2.0, 20.0, 10.0, 5.0, 2.0, 0),
    ("dlog", 15.0, 2.5, 4.0, 2.0, 1.0, 0.4, 16),
]


def has_pm_fast(mask: np.ndarray) -> bool:
    """Fast Hopcroft-Karp unweighted perfect matching feasibility check."""
    if not (mask.any(axis=1).all() and mask.any(axis=0).all()):
        return False
    m = maximum_bipartite_matching(csr_matrix(mask), perm_type="column")
    return bool((m >= 0).all())


def find_max_min_fast(R: np.ndarray) -> int:
    """Exact bottleneck max-min weight w* such that (R >= w*) has a perfect matching."""
    w_hi = int(min(R.max(axis=1).min(), R.max(axis=0).min()))
    if w_hi <= 0:
        return 0
    if has_pm_fast(R >= w_hi):
        return w_hi
    vals = np.unique(R[(R > 0) & (R < w_hi)])
    if len(vals) == 0:
        return 0
    lo, hi = 0, len(vals) - 1
    best_w = int(vals[0])
    while lo <= hi:
        mid = (lo + hi) // 2
        w = int(vals[mid])
        if has_pm_fast(R >= w):
            best_w = w
            lo = mid + 1
        else:
            hi = mid - 1
    return best_w


def step_cost_matching(
    R: np.ndarray,
    w: int,
    cfg: tuple[str, float, float, float, float, float, float, int],
    rng: np.random.Generator | None = None,
    noise: float = 0.0,
    ban_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Solve weighted bipartite matching on (R >= w) with degree-chain costs."""
    n = R.shape[0]
    mode, c_deg, deg_pow, c_2w, c_half, c_3w, c_qtr, mod_ratio = cfg
    feas = R >= w
    soft_ban = False
    if ban_mask is not None:
        feas_unbanned = feas & (~ban_mask)
        if has_pm_fast(feas_unbanned):
            feas = feas_unbanned
        else:
            soft_ban = True

    rem = np.where(feas, R - w, 0)
    is_z = rem == 0
    pos = R > 0
    rdeg = pos.sum(axis=1, keepdims=True).astype(np.float64)
    cdeg = pos.sum(axis=0, keepdims=True).astype(np.float64)
    z_bon = -(10000.0 + c_deg * (rdeg**deg_pow + cdeg**deg_pow))

    if mode == "dlog":
        nz_c = np.log2(np.maximum(rem, 1) / np.maximum(R, 1).astype(np.float64))
    elif mode == "logrem":
        nz_c = np.log1p(rem)
    elif mode == "hybrid":
        nz_c = np.log2(np.maximum(rem, 1) / np.maximum(R, 1).astype(np.float64)) + 0.25 * np.log1p(rem)
    else:
        nz_c = np.zeros((n, n), dtype=np.float64)

    if c_2w:
        nz_c = nz_c - c_2w * (rem == w)
    if c_3w:
        nz_c = nz_c - c_3w * (rem == 2 * w)
    if c_half:
        nz_c = nz_c - c_half * (rem * 2 == w)
    if c_qtr:
        nz_c = nz_c - c_qtr * (rem * 4 == w)

    if mod_ratio > 0 and w >= mod_ratio:
        q = 1
        limit_q = w // mod_ratio
        while q * 2 <= limit_q:
            q *= 2
        if q > 1:
            nz_c = nz_c - 2.0 * (rem % q == 0) - 0.8 * (rem % max(1, q // 2) == 0)

    BIG = 1e15
    cost = np.where(feas, np.where(is_z, z_bon, nz_c), BIG)
    if soft_ban and ban_mask is not None:
        cost = cost + 50.0 * ban_mask
    if noise > 0.0 and rng is not None:
        cost = cost + rng.uniform(0.0, noise, size=(n, n))
    _, ci = linear_sum_assignment(cost)
    return ci


def rollout(
    R_in: np.ndarray,
    cfg: tuple[str, float, float, float, float, float, float, int],
    rng: np.random.Generator | None = None,
    noise: float = 0.0,
    limit: int = 99999,
) -> list[tuple[int, np.ndarray]] | None:
    """Rollout exact Birkhoff decomposition with König degree lower-bound pruning."""
    n = R_in.shape[0]
    R = R_in.copy()
    rows = np.arange(n)
    terms: list[tuple[int, np.ndarray]] = []
    while int(R[0].sum()) > 0:
        pos = R > 0
        max_deg = int(max(pos.sum(axis=1).max(), pos.sum(axis=0).max()))
        if len(terms) + max_deg > limit:
            return None
        w = find_max_min_fast(R)
        ci = step_cost_matching(R, w, cfg, rng=rng, noise=noise)
        w_act = int(R[rows, ci].min())
        R[rows, ci] -= w_act
        terms.append((w_act, ci))
    return terms


def eval_profile_worker(args: tuple[np.ndarray, int]) -> tuple[int, list[tuple[int, np.ndarray]]]:
    D, prof_idx = args
    ts = rollout(D, PROFILES[prof_idx])
    assert ts is not None
    return prof_idx, ts


def decomposition_hash(terms: list[tuple[int, np.ndarray]]) -> bytes:
    ordered = sorted((w, tuple(p.tolist())) for w, p in terms)
    h = hashlib.blake2b(digest_size=16)
    for w, pt in ordered:
        h.update(f"{w}:{pt};".encode("ascii"))
    return h.digest()


def _repair_submatrix(
    M: np.ndarray,
    m_orig: int,
    rng: np.random.Generator,
) -> list[tuple[int, np.ndarray]] | None:
    """Repair small sparse submatrix M; returns best solution with length <= m_orig (or None)."""
    best: list[tuple[int, np.ndarray]] | None = None
    cands = [
        PROFILES[int(rng.integers(0, len(PROFILES)))],
        PROFILES[int(rng.integers(0, len(PROFILES)))],
    ]
    for cfg in cands:
        ns = float(rng.choice([0.3, 0.8, 1.5, 3.0]))
        sub = rollout(M, cfg, rng=rng, noise=ns, limit=m_orig)
        if sub is not None and (best is None or len(sub) < len(best)):
            best = sub
        if best is not None and len(best) < m_orig:
            return best

    # Occasional sub-weight first step when m <= 20
    if m_orig <= 20:
        wm = find_max_min_fast(M)
        nz = M[(M > 0) & (M < wm)]
        if len(nz) > 0:
            vals, cnts = np.unique(nz, return_counts=True)
            top_i = int(np.argmax(cnts))
            wc = int(vals[top_i])
            if int(cnts[top_i]) >= 3 and has_pm_fast(M >= wc):
                n = M.shape[0]
                rows = np.arange(n)
                M2 = M.copy()
                cfg0 = PROFILES[0]
                ci = step_cost_matching(M2, wc, cfg0, rng=rng, noise=0.5)
                wa = int(M2[rows, ci].min())
                M2[rows, ci] -= wa
                tail = rollout(M2, cfg0, rng=rng, noise=0.4, limit=m_orig - 1)
                if tail is not None:
                    sub = [(wa, ci)] + tail
                    if best is None or len(sub) < len(best):
                        best = sub
    return best


def worker_round(
    args: tuple[np.ndarray, list[tuple[int, np.ndarray]], int, float, int, int],
) -> tuple[list[tuple[int, np.ndarray]], list[tuple[int, np.ndarray]] | None, int, int]:
    """One synchronized parallel search round combining Pilot Sweep (75%) and Resonant LNS (25%)."""
    D, start_terms, best_cfg_idx, round_time, seed, worker_id = args
    n = D.shape[0]
    rows = np.arange(n)
    rng = np.random.default_rng(seed)
    t_end = time.time() + round_time

    best_terms = list(start_terms)
    work_terms = list(start_terms)
    drift_terms: list[tuple[int, np.ndarray]] | None = None
    drift_worker = (worker_id % 4) == 3

    def build_res_list(ts: list[tuple[int, np.ndarray]]) -> list[np.ndarray]:
        rlist = [D.copy()]
        cur = D.copy()
        for w, p in ts:
            cur = cur.copy()
            cur[rows, p] -= w
            rlist.append(cur)
        return rlist

    res_list = build_res_list(work_terms)
    probes = 0
    lns_iters = 0
    step_ctr = 0

    while time.time() < t_end:
        step_ctr += 1
        do_lns = (step_ctr % 4) == 0

        if not do_lns:
            # Pilot Sweep probe
            k = len(work_terms)
            if k <= 5:
                continue
            if rng.random() < 0.65:
                lo_t = min(k - 4, max(1, k // 2))
                t = int(rng.integers(lo_t, max(lo_t + 1, k - 3)))
            else:
                hi_t = max(1, min(k - 4, k // 2))
                t = int(rng.integers(0, hi_t))

            R_t = res_list[t]
            rem_len = k - t
            limit = rem_len if drift_worker else (rem_len - 1)
            if limit <= 1:
                continue

            probes += 1
            variant = int(rng.integers(0, 3))
            cfg = PROFILES[int(rng.integers(0, len(PROFILES)))]
            ns = float(rng.choice([0.2, 0.6, 1.5, 4.0, 10.0]))
            n_pert = int(rng.integers(1, min(4, limit) + 1))

            R_sim = R_t.copy()
            pre: list[tuple[int, np.ndarray]] = []
            # Check König bound before rollout
            for p_idx in range(n_pert):
                if int(R_sim[0].sum()) == 0:
                    break
                wm = find_max_min_fast(R_sim)
                ban_mask = None
                if p_idx == 0 and variant == 0:
                    ban_mask = np.zeros((n, n), dtype=bool)
                    orig_p = work_terms[t][1]
                    ban_rows = rng.choice(n, size=min(n, int(rng.integers(1, 4))), replace=False)
                    ban_mask[ban_rows, orig_p[ban_rows]] = True
                elif p_idx == 0 and variant == 2 and wm <= 25:
                    nz = R_sim[(R_sim > 0) & (R_sim < wm)]
                    if len(nz) > 0:
                        vals, cnts = np.unique(nz, return_counts=True)
                        top_i = int(np.argmax(cnts))
                        wc = int(vals[top_i])
                        if int(cnts[top_i]) >= max(3, n // 3) and has_pm_fast(R_sim >= wc):
                            wm = wc

                ci = step_cost_matching(R_sim, wm, cfg, rng=rng, noise=ns, ban_mask=ban_mask)
                wa = int(R_sim[rows, ci].min())
                R_sim[rows, ci] -= wa
                pre.append((wa, ci))

            if int(R_sim[0].sum()) == 0:
                suf: list[tuple[int, np.ndarray]] | None = []
            else:
                comp_cfg = PROFILES[best_cfg_idx] if (probes % 2 == 0) else cfg
                suf = rollout(R_sim, comp_cfg, limit=limit - len(pre))

            if suf is not None:
                cand = work_terms[:t] + pre + suf
                if len(cand) < len(best_terms):
                    best_terms = cand
                    work_terms = cand
                    res_list = build_res_list(work_terms)
                    drift_terms = None
                elif len(cand) <= len(work_terms):
                    work_terms = cand
                    res_list = build_res_list(work_terms)
                    if drift_worker and len(cand) == len(best_terms):
                        drift_terms = cand
        else:
            # Resonant & Large-Window Plateau-LNS
            lns_iters += 1
            k = len(work_terms)
            if k < 8:
                continue
            m = int(rng.integers(6, min(48, k) + 1))
            sel_mode = lns_iters % 4

            if sel_mode == 0:
                # Additive resonance cluster: w_a + w_b == w_c + overlap growth
                w_to_idx: dict[int, list[int]] = {}
                for ii, (wi, _) in enumerate(work_terms):
                    w_to_idx.setdefault(wi, []).append(ii)
                seed_set: list[int] = []
                for _ in range(15):
                    a, b = int(rng.integers(0, k)), int(rng.integers(0, k))
                    if a == b:
                        continue
                    s = work_terms[a][0] + work_terms[b][0]
                    if s in w_to_idx:
                        c = int(rng.choice(w_to_idx[s]))
                        if c != a and c != b:
                            seed_set = [a, b, c]
                            break
                if not seed_set:
                    c3 = rng.integers(0, k, size=3)
                    seed_set = [int(min(c3, key=lambda x: work_terms[int(x)][0]))]
                chosen = list(seed_set)
                chosen_set = set(chosen)
                cov = np.zeros((n, n), dtype=bool)
                for j in chosen:
                    cov[rows, work_terms[j][1]] = True
                while len(chosen) < m:
                    pool = rng.choice(k, size=min(k, 40), replace=False) if k > 50 else range(k)
                    best_j, best_ov = -1, -1
                    for j in pool:
                        j = int(j)
                        if j in chosen_set:
                            continue
                        ov = int(cov[rows, work_terms[j][1]].sum())
                        if ov > best_ov:
                            best_ov, best_j = ov, j
                    if best_j < 0:
                        break
                    chosen.append(best_j)
                    chosen_set.add(best_j)
                    cov[rows, work_terms[best_j][1]] = True
                idx = chosen
            elif sel_mode == 1:
                # Small-weight overlap cluster
                c3 = rng.integers(0, k, size=3)
                first = int(min(c3, key=lambda x: work_terms[int(x)][0]))
                chosen = [first]
                chosen_set = {first}
                cov = np.zeros((n, n), dtype=bool)
                cov[rows, work_terms[first][1]] = True
                while len(chosen) < m:
                    pool = rng.choice(k, size=min(k, 40), replace=False) if k > 50 else range(k)
                    best_j, best_ov = -1, -1
                    for j in pool:
                        j = int(j)
                        if j in chosen_set:
                            continue
                        ov = int(cov[rows, work_terms[j][1]].sum())
                        if ov > best_ov:
                            best_ov, best_j = ov, j
                    if best_j < 0:
                        break
                    chosen.append(best_j)
                    chosen_set.add(best_j)
                    cov[rows, work_terms[best_j][1]] = True
                idx = chosen
            elif sel_mode == 2:
                # Tail + 0..2 extra overlapping terms (use sorted order without mutating work_terms!)
                order = sorted(range(k), key=lambda x: -work_terms[x][0])
                ext_cnt = int(rng.integers(0, 3))
                m_tail = max(4, m - ext_cnt)
                tail_idx = order[k - m_tail :]
                if ext_cnt > 0 and k > m_tail:
                    cov = np.zeros((n, n), dtype=bool)
                    for j in tail_idx:
                        cov[rows, work_terms[j][1]] = True
                    head_pool = rng.choice(k - m_tail, size=min(k - m_tail, 30), replace=False)
                    scored = sorted(
                        [(int(cov[rows, work_terms[order[int(pos)]][1]].sum()), order[int(pos)]) for pos in head_pool],
                        reverse=True,
                    )
                    idx = [j for _, j in scored[:ext_cnt]] + tail_idx
                else:
                    idx = tail_idx
            else:
                # Contiguous weight-sorted band (use sorted order without mutating work_terms!)
                order = sorted(range(k), key=lambda x: -work_terms[x][0])
                start = int(rng.integers(0, k - m + 1))
                idx = order[start : start + m]

            assert len(idx) == len(set(idx)), "Duplicate index in LNS subset"

            M = np.zeros((n, n), dtype=np.int64)
            for j in idx:
                w, p = work_terms[j]
                M[rows, p] += w

            sub = _repair_submatrix(M, len(idx), rng)
            if sub is not None and len(sub) <= len(idx):
                idx_set = set(idx)
                new_work = [work_terms[j] for j in range(k) if j not in idx_set] + sub
                new_work.sort(key=lambda x: -x[0])
                work_terms = new_work
                res_list = build_res_list(work_terms)
                if len(work_terms) < len(best_terms):
                    best_terms = list(work_terms)
                    drift_terms = None
                elif drift_worker and len(work_terms) == len(best_terms):
                    drift_terms = list(work_terms)

    verify_exact_matrix(D, best_terms, int(D[0].sum()))
    if drift_terms is not None:
        verify_exact_matrix(D, drift_terms, int(D[0].sum()))
    return best_terms, drift_terms, probes, lns_iters


def verify_exact_matrix(D: np.ndarray, terms: list[tuple[int, np.ndarray]], scale: int) -> None:
    n = D.shape[0]
    rows = np.arange(n)
    rec = np.zeros((n, n), dtype=np.int64)
    w_sum = 0
    for w, p in terms:
        assert isinstance(w, (int, np.integer)) and int(w) > 0
        assert len(p) == n and set(int(x) for x in p) == set(range(n))
        rec[rows, p] += int(w)
        w_sum += int(w)
    assert w_sum == scale, f"Weight sum {w_sum} != scale {scale}"
    assert np.array_equal(rec, D), "Exact integer reconstruction failed!"


def save_qoblib_solution(
    inst: dict,
    terms: list[tuple[int, np.ndarray]],
    out_path: str,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ordered = sorted(terms, key=lambda x: -x[0])
    weights = [int(w) for w, _ in ordered]
    perms = [int(c) + 1 for _, p in ordered for c in p]
    payload = {
        "1": {
            "id": inst["id"],
            "scaled_doubly_stochastic_matrix": [
                int(x) for x in inst["scaled_doubly_stochastic_matrix"]
            ],
            "weights": weights,
            "permutations": perms,
        }
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def solve_instance(
    inst: dict,
    sota_entry: dict,
    pool: ProcessPoolExecutor,
    n_workers: int = 12,
    n_rounds: int = 4,
    round_secs: float = 10.0,
    extra_round_if_tied: bool = True,
) -> dict:
    iid = inst["id"]
    n = int(inst["n"])
    scale = int(inst["scale"])
    D = np.array(inst["scaled_doubly_stochastic_matrix"], dtype=np.int64).reshape(n, n)
    main_bkv = sota_entry.get("main_bkv")
    true_sota = sota_entry.get("true_sota")

    t_start = time.time()
    # Step A: Evaluate all 14 profiles in parallel
    prof_results = list(pool.map(eval_profile_worker, [(D, i) for i in range(len(PROFILES))]))
    prof_results.sort(key=lambda x: len(x[1]))
    best_cfg_idx, best_terms = prof_results[0]
    best_terms = sorted(best_terms, key=lambda x: -x[0])
    verify_exact_matrix(D, best_terms, scale)

    # Diversity seeds: up to 3 distinct decompositions of equal length
    seeds_pool: list[list[tuple[int, np.ndarray]]] = [best_terms]
    seen_hashes = {decomposition_hash(best_terms)}
    for _, ts in prof_results[1:]:
        if len(ts) == len(best_terms):
            h = decomposition_hash(ts)
            if h not in seen_hashes:
                seen_hashes.add(h)
                seeds_pool.append(sorted(ts, key=lambda x: -x[0]))
                if len(seeds_pool) >= 3:
                    break

    print(
        f"\n[{iid}] n={n} scale={scale} | main={main_bkv} true_sota={true_sota} | "
        f"init_k={len(best_terms)} (prof {best_cfg_idx}: {PROFILES[best_cfg_idx][0]}) [{time.time()-t_start:.2f}s]"
    )

    total_probes = 0
    total_lns = 0
    rnd = 0
    max_rounds = n_rounds

    while rnd < max_rounds:
        rnd += 1
        tasks = []
        for wid in range(n_workers):
            if wid < 2 and len(seeds_pool) > 1:
                st = seeds_pool[1 % len(seeds_pool)]
            elif wid < 4 and len(seeds_pool) > 2:
                st = seeds_pool[2 % len(seeds_pool)]
            else:
                st = best_terms
            worker_seed = (hash(iid) & 0xFFFFFFFF) ^ (rnd * 1009 + wid * 97)
            tasks.append((D, st, best_cfg_idx, round_secs, worker_seed, wid))

        results = list(pool.map(worker_round, tasks))
        prev_k = len(best_terms)

        # Gather best & distinct equal-length drift states
        cand_best = min((r[0] for r in results), key=len)
        total_probes += sum(r[2] for r in results)
        total_lns += sum(r[3] for r in results)

        if len(cand_best) < len(best_terms):
            best_terms = sorted(cand_best, key=lambda x: -x[0])
            verify_exact_matrix(D, best_terms, scale)
            seeds_pool = [best_terms]
            seen_hashes = {decomposition_hash(best_terms)}

        for b_ts, d_ts, _, _ in results:
            for ts_c in (b_ts, d_ts):
                if ts_c is not None and len(ts_c) == len(best_terms) and len(seeds_pool) < 3:
                    verify_exact_matrix(D, ts_c, scale)
                    h = decomposition_hash(ts_c)
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        seeds_pool.append(sorted(ts_c, key=lambda x: -x[0]))

        tag = ""
        if true_sota is not None and len(best_terms) < true_sota:
            tag = f" *** STRICT #1 WORLD RECORD (-{true_sota - len(best_terms)} vs PR95) ***"
        elif true_sota is not None and len(best_terms) == true_sota:
            tag = " (TIES PR95)"
        elif main_bkv is not None and len(best_terms) < main_bkv:
            tag = f" (beats main by {main_bkv - len(best_terms)})"

        print(
            f"  round {rnd}/{max_rounds}: k={len(best_terms)} "
            f"(was {prev_k}, seeds={len(seeds_pool)}, probes={total_probes}, lns={total_lns}) "
            f"[{time.time()-t_start:.1f}s]{tag}"
        )

        # Adaptive bonus once base rounds complete
        if extra_round_if_tied and rnd == n_rounds and true_sota is not None:
            if len(best_terms) in (true_sota, true_sota + 1):
                max_rounds = n_rounds + 2
                extra_round_if_tied = False
                print(f"  -> Close to SOTA ({len(best_terms)} vs {true_sota}); adding 2 breakthrough rounds")
            elif len(best_terms) < true_sota:
                max_rounds = n_rounds + 1
                extra_round_if_tied = False
                print(f"  -> Already #1 ({len(best_terms)} < {true_sota}); adding 1 polish round")

    saved_path = None
    beats_main = main_bkv is not None and len(best_terms) < main_bkv
    beats_all_prs = true_sota is not None and len(best_terms) < true_sota
    if beats_main:
        out_path = os.path.join(SUBMISSIONS_DIR, f"{iid}_solution.json")
        save_qoblib_solution(inst, best_terms, out_path)
        saved_path = os.path.relpath(out_path, BASE_DIR).replace("\\", "/")

    return {
        "id": iid,
        "n": n,
        "scale": scale,
        "our_k": len(best_terms),
        "main_bkv": main_bkv,
        "pr63_bkv": sota_entry.get("pr63_bkv"),
        "pr95_bkv": sota_entry.get("pr95_bkv"),
        "true_sota": true_sota,
        "beats_main": beats_main,
        "beats_all_prs": beats_all_prs,
        "elapsed_s": round(time.time() - t_start, 2),
        "probes": total_probes,
        "lns_iters": total_lns,
        "solution_file": saved_path,
    }


def load_blind_instances(tier_filter: int | None = None, ids_filter: set[str] | None = None) -> list[dict]:
    if tier_filter == 32:
        files = ["qbench_32_dense_blind.json"]
    elif tier_filter == 48:
        files = ["qbench_48_dense_blind.json"]
    elif tier_filter == 64:
        files = ["qbench_64_dense_blind.json"]
    elif tier_filter == 100:
        files = ["qbench_100_dense_blind.json"]
    else:
        files = [
            "qbench_100_dense_blind.json",
            "qbench_64_dense_blind.json",
            "qbench_48_dense_blind.json",
            "qbench_32_dense_blind.json",
        ]

    loaded = []
    for fname in files:
        fpath = os.path.join(BLIND_DIR, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Deterministic ordering by numeric key
        for k in sorted(data.keys(), key=lambda x: int(x) if x.isdigit() else 9999):
            entry = data[k]
            if ids_filter is not None and entry["id"] not in ids_filter:
                continue
            loaded.append(entry)

    if tier_filter == 32 and ids_filter is None:
        # Run first 5 of B32_1024_* unless explicit ids given
        loaded = loaded[:5]
    return loaded


def main():
    parser = argparse.ArgumentParser(description="Parallel Birkhoff Decomposition Solver")
    parser.add_argument("--tier", type=int, choices=[32, 48, 64, 100], default=None)
    parser.add_argument("--instances", nargs="*", default=None, help="Explicit instance IDs")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--round-secs", type=float, default=None)
    parser.add_argument("--no-extra", action="store_true")
    args = parser.parse_args()

    default_schedule = {
        100: (4, 10.0),
        64: (3, 7.0),
        48: (3, 5.0),
        32: (3, 5.0),
    }
    n_rounds, round_secs = default_schedule.get(args.tier or 64, (4, 8.0))
    if args.rounds is not None:
        n_rounds = args.rounds
    if args.round_secs is not None:
        round_secs = args.round_secs

    with open(SOTA_PATH, "r", encoding="utf-8") as f:
        sota_table = json.load(f)

    ids_filter = set(args.instances) if args.instances else None
    instances = load_blind_instances(tier_filter=args.tier, ids_filter=ids_filter)
    if not instances:
        raise ValueError("No matching blind instances found.")

    if os.path.exists(SUMMARY_PATH):
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {}

    print(
        f"Starting solver: {len(instances)} instances | workers={args.workers} | "
        f"base_rounds={n_rounds} x {round_secs}s"
    )
    os.makedirs(SUBMISSIONS_DIR, exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for inst in instances:
            iid = inst["id"]
            res = solve_instance(
                inst=inst,
                sota_entry=sota_table[iid],
                pool=pool,
                n_workers=args.workers,
                n_rounds=n_rounds,
                round_secs=round_secs,
                extra_round_if_tied=not args.no_extra,
            )
            # Only overwrite summary if new run is at least as good
            prev = summary.get(iid)
            if prev is None or res["our_k"] <= prev["our_k"]:
                summary[iid] = res
            with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

    wr = sum(1 for v in summary.values() if v.get("beats_all_prs"))
    bm = sum(1 for v in summary.values() if v.get("beats_main"))
    print(f"\n=== Summary so far ({len(summary)} solved): {bm} beat main, {wr} STRICT #1 WORLD RECORDS ===")


if __name__ == "__main__":
    main()
