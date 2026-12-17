"""Independent exact-integer verifier for QOBLIB 03-birkhoff submissions.

Replicates QOBLIB's official checker (03-birkhoff/check/src/bin/check_birkhoff.rs v1.2)
with exact Python arbitrary-precision integers (zero tolerance, epsilon = 0).
Also runs a parity self-test on official B64_4096_1.bst.json and audits blind-input integrity.
"""

from __future__ import annotations

import glob
import json
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "raw_instances")
BLIND_DIR = os.path.join(BASE_DIR, "blind_instances")
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")
SOTA_PATH = os.path.join(BASE_DIR, "sota_table.json")
SOLVER_PATH = os.path.join(BASE_DIR, "solver.py")
REPORT_PATH = os.path.join(BASE_DIR, "verified_records.json")


def check_exact_birkhoff(inst: dict, sol: dict) -> tuple[bool, int, str]:
    """Exact integer version of check_birkhoff.rs v1.2 with tolerance = 0."""
    n = int(inst["n"])
    scale = int(inst["scale"])
    target = [int(x) for x in inst["scaled_doubly_stochastic_matrix"]]

    if sol.get("id") != inst.get("id"):
        return False, 0, f"id mismatch: {sol.get('id')} != {inst.get('id')}"

    sol_mat = sol.get("scaled_doubly_stochastic_matrix")
    if sol_mat != target:
        return False, 0, "scaled_doubly_stochastic_matrix does not match official instance"

    weights = sol.get("weights", [])
    perms = sol.get("permutations", [])
    if not weights:
        return False, 0, "empty weights"

    # Strict exact positive integer check
    int_weights: list[int] = []
    for i, w in enumerate(weights):
        if isinstance(w, bool) or not isinstance(w, int):
            return False, 0, f"weight[{i}]={w!r} is not an exact integer"
        if w <= 0:
            return False, 0, f"weight[{i}]={w} must be strictly positive"
        int_weights.append(w)

    if sum(int_weights) != scale:
        return False, 0, f"weight sum {sum(int_weights)} != scale {scale}"

    k = len(int_weights)
    if len(perms) != k * n:
        return False, k, f"permutations len {len(perms)} != k*n ({k*n})"

    expected_set = set(range(1, n + 1))
    rec = [0] * (n * n)
    for i in range(k):
        block = perms[i * n : (i + 1) * n]
        if any(isinstance(v, bool) or not isinstance(v, int) for v in block):
            return False, k, f"non-integer entry in permutation {i + 1}"
        if set(block) != expected_set:
            return False, k, f"invalid permutation {i + 1}: {block}"
        w = int_weights[i]
        for row in range(n):
            col = block[row] - 1
            rec[row * n + col] += w

    max_abs_err = max(abs(t - r) for t, r in zip(target, rec))
    sq_frob = sum((t - r) * (t - r) for t, r in zip(target, rec))
    if max_abs_err != 0 or sq_frob != 0:
        return False, k, f"exact reconstruction error: max_abs={max_abs_err}, sq_frob={sq_frob}"

    return True, k, "OK (eps=0 exact integer match)"


def audit_blind_integrity() -> None:
    with open(SOLVER_PATH, "r", encoding="utf-8") as f:
        solver_src = f.read()
    # Strip docstring/comments check? Even simpler: ensure raw_instances never appears in solver.py
    if re.search(r"raw_instances", solver_src):
        raise AssertionError("solver.py must never reference raw_instances!")

    blind_files = sorted(glob.glob(os.path.join(BLIND_DIR, "*.json")))
    assert len(blind_files) >= 4, "Missing blind_instances JSON files"
    for bf in blind_files:
        with open(bf, "r", encoding="utf-8") as f:
            txt = f.read()
        if '"weights"' in txt or '"permutations"' in txt:
            raise AssertionError(f"Generator key leaked in blind file {bf}")
    print(f"[AUDIT] Blind-input integrity PASSED ({len(blind_files)} blind files, zero generator references in solver.py)")


def parity_selftest(raw_instances: dict[str, dict]) -> None:
    bst_path = os.path.join(RAW_DIR, "B64_4096_1.bst.json")
    with open(bst_path, "r", encoding="utf-8") as f:
        bst_data = json.load(f)
    sol = next(iter(bst_data.values()))
    inst = raw_instances[sol["id"]]
    # Official .bst.json might serialize exact integers or integer floats; support check on integer parity
    weights_raw = sol["weights"]
    sol_norm = dict(sol)
    sol_norm["weights"] = [
        int(w) if isinstance(w, float) and w.is_integer() else w for w in weights_raw
    ]
    ok, k, msg = check_exact_birkhoff(inst, sol_norm)
    assert ok and k == 253, f"Parity self-test failed on B64_4096_1.bst.json: ok={ok}, k={k}, msg={msg}"
    print(f"[PARITY] Official QOBLIB B64_4096_1.bst.json verified: k={k}, {msg}")


def load_raw_instances() -> dict[str, dict]:
    raw_map: dict[str, dict] = {}
    for rf in sorted(glob.glob(os.path.join(RAW_DIR, "qbench_*_dense.json"))):
        with open(rf, "r", encoding="utf-8") as f:
            data = json.load(f)
        for val in data.values():
            if isinstance(val, dict) and "id" in val:
                raw_map[val["id"]] = val
    return raw_map


def main() -> None:
    audit_blind_integrity()
    raw_map = load_raw_instances()
    parity_selftest(raw_map)

    with open(SOTA_PATH, "r", encoding="utf-8") as f:
        sota_table = json.load(f)

    sol_files = sorted(glob.glob(os.path.join(SUBMISSIONS_DIR, "*_solution.json")))
    records: list[dict] = []

    for sf in sol_files:
        with open(sf, "r", encoding="utf-8") as f:
            data = json.load(f)
        sol = next(iter(data.values()))
        iid = sol["id"]
        inst = raw_map[iid]
        ok, k, msg = check_exact_birkhoff(inst, sol)
        if not ok:
            raise AssertionError(f"VERIFICATION FAILED for {sf}: {msg}")

        sota = sota_table[iid]
        main_bkv = sota["main_bkv"]
        pr63_bkv = sota["pr63_bkv"]
        pr95_bkv = sota["pr95_bkv"]
        true_sota = sota["true_sota"]
        lb = sota["lb"]

        beats_main = main_bkv is not None and k < main_bkv
        beats_all_prs = true_sota is not None and k < true_sota
        ties_pr95 = true_sota is not None and k == true_sota

        records.append(
            {
                "id": iid,
                "n": int(inst["n"]),
                "scale": int(inst["scale"]),
                "our_k": k,
                "main_bkv": main_bkv,
                "pr63_bkv": pr63_bkv,
                "pr95_bkv": pr95_bkv,
                "true_sota": true_sota,
                "lb": lb,
                "margin_vs_main": (main_bkv - k) if main_bkv is not None else None,
                "margin_vs_sota": (true_sota - k) if true_sota is not None else None,
                "beats_main": beats_main,
                "beats_all_prs": beats_all_prs,
                "ties_pr95": ties_pr95,
                "exact_eps0": True,
                "file": os.path.relpath(sf, BASE_DIR).replace("\\", "/"),
            }
        )

    # Sort strict #1 world records first (largest margin vs SOTA, then largest n), then ties/main-beats
    records.sort(key=lambda r: (not r["beats_all_prs"], -(r["margin_vs_sota"] or -999), -r["n"], r["id"]))

    strict_wr = [r for r in records if r["beats_all_prs"]]
    ties = [r for r in records if not r["beats_all_prs"] and r["ties_pr95"]]
    main_only = [r for r in records if not r["beats_all_prs"] and not r["ties_pr95"] and r["beats_main"]]

    print(f"\n=== STRICT #1 WORLD RECORDS BEATING MAIN + PR#63 + PR#95 ({len(strict_wr)}) ===")
    print(f"{'Instance':13s} | {'n':>3s} | {'ours':>4s} | {'PR95':>4s} | {'PR63':>4s} | {'main':>4s} | {'-SOTA':>5s} | {'-main':>5s} | status")
    print("-" * 82)
    for r in strict_wr:
        print(
            f"{r['id']:13s} | {r['n']:3d} | {r['our_k']:4d} | {str(r['pr95_bkv']):>4s} | "
            f"{str(r['pr63_bkv']):>4s} | {str(r['main_bkv']):>4s} | "
            f"{'+'+str(r['margin_vs_sota']):>5s} | {'+'+str(r['margin_vs_main']):>5s} | VERIFIED eps=0 #1"
        )

    print(f"\n=== TIES PR#95 & BEATS MAIN ({len(ties)}) | OTHER MAIN-BEATS ({len(main_only)}) ===")
    for r in ties + main_only:
        tag = "TIE PR#95" if r["ties_pr95"] else f"gap {r['our_k'] - r['true_sota']:+d} vs PR95"
        print(
            f"{r['id']:13s} | n={r['n']:3d} | ours={r['our_k']:4d} | PR95={r['pr95_bkv']:4d} | "
            f"main={r['main_bkv']:4d} (+{r['margin_vs_main']}) | {tag}"
        )

    report = {
        "total_verified": len(records),
        "strict_world_records": len(strict_wr),
        "ties_pr95": len(ties),
        "main_improvements": sum(1 for r in records if r["beats_main"]),
        "total_main_reduction": sum(r["margin_vs_main"] for r in records if r["margin_vs_main"]),
        "total_sota_reduction": sum(r["margin_vs_sota"] for r in strict_wr if r["margin_vs_sota"]),
        "records": records,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved verified report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
