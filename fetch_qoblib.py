"""Download QOBLIB 03-birkhoff dense instances, strip generator fields, and parse live SOTA."""

import csv
import io
import json
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "raw_instances")
BLIND_DIR = os.path.join(BASE_DIR, "blind_instances")

INSTANCE_FILES = [
    ("qbench_32_dense.json", "qbench_32_dense_blind.json"),
    ("qbench_48_dense.json", "qbench_48_dense_blind.json"),
    ("qbench_64_dense.json", "qbench_64_dense_blind.json"),
    ("qbench_100_dense.json", "qbench_100_dense_blind.json"),
]

RAW_BASE_URL = "https://raw.githubusercontent.com/ZIB-AOPT/QOBLIB/main/03-birkhoff"
PR95_README_URL = (
    "https://raw.githubusercontent.com/tg90000/QOBLIB/"
    "d24ae964203d081e345d88725084fbc2ef0f6bda/"
    "03-birkhoff/submissions/20261020_RecoverCertifySearch_Czegel/README.md"
)
PR63_BASE_URL = (
    "https://raw.githubusercontent.com/marcinjkaminski/QOBLIB-4colors/"
    "9b920f303e8ab8c94b5703e3d833255433952886/"
    "03-birkhoff/submissions/20260908_4colors-Optimizer_4colors"
)


def fetch_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def fetch_and_strip_instances() -> list[dict]:
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(BLIND_DIR, exist_ok=True)

    # Download official B64_4096_1.bst.json for verifier parity self-testing
    bst_path = os.path.join(RAW_DIR, "B64_4096_1.bst.json")
    bst_text = fetch_text(f"{RAW_BASE_URL}/solutions/B64_4096_1.bst.json")
    with open(bst_path, "w", encoding="utf-8") as f:
        f.write(bst_text)

    meta_list = []
    for raw_name, blind_name in INSTANCE_FILES:
        raw_path = os.path.join(RAW_DIR, raw_name)
        raw_text = fetch_text(f"{RAW_BASE_URL}/instances/{raw_name}")
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(raw_text)

        raw_data = json.loads(raw_text)
        blind_data = {}
        for key, val in raw_data.items():
            if not isinstance(val, dict) or "scaled_doubly_stochastic_matrix" not in val:
                continue
            blind_entry = {
                "id": val["id"],
                "n": int(val["n"]),
                "scale": int(val["scale"]),
                "scaled_doubly_stochastic_matrix": [
                    int(x) for x in val["scaled_doubly_stochastic_matrix"]
                ],
            }
            blind_data[key] = blind_entry
            meta_list.append(
                {
                    "id": blind_entry["id"],
                    "n": blind_entry["n"],
                    "scale": blind_entry["scale"],
                    "file": blind_name,
                    "raw_file": raw_name,
                    "key": key,
                }
            )

        blind_path = os.path.join(BLIND_DIR, blind_name)
        with open(blind_path, "w", encoding="utf-8") as f:
            json.dump(blind_data, f, indent=2)

    # Audit blind_instances strictly for zero leaked generator keys
    for _, blind_name in INSTANCE_FILES:
        blind_path = os.path.join(BLIND_DIR, blind_name)
        with open(blind_path, "r", encoding="utf-8") as f:
            txt = f.read()
        if '"weights"' in txt or '"permutations"' in txt:
            raise AssertionError(f"Generator field leaked into {blind_path}!")
        parsed = json.loads(txt)
        for k, entry in parsed.items():
            assert set(entry.keys()) == {
                "id",
                "n",
                "scale",
                "scaled_doubly_stochastic_matrix",
            }, f"Unexpected keys in {blind_name}[{k}]: {entry.keys()}"

    return meta_list


def parse_main_bkv() -> dict[str, int]:
    md = fetch_text(f"{RAW_BASE_URL}/solutions/README.md")
    out = {}
    for line in md.splitlines():
        if line.startswith("| B"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 2:
                try:
                    out[parts[0]] = int(parts[1])
                except ValueError:
                    pass
    return out


def parse_pr95_table() -> dict[str, dict]:
    md = fetch_text(PR95_README_URL)
    out = {}
    for line in md.splitlines():
        if line.startswith("| B"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 7:
                try:
                    out[parts[0]] = {
                        "pr95_bkv": int(parts[2]),
                        "lb": int(parts[3]),
                        "pr95_runs": parts[5],
                        "pr95_mean": float(parts[6]),
                    }
                except ValueError:
                    pass
    return out


def fetch_single_pr63(inst_id: str) -> tuple[str, int | None]:
    url = f"{PR63_BASE_URL}/{inst_id}/{inst_id}_summary.csv"
    try:
        txt = fetch_text(url, timeout=15)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return inst_id, None
        raise
    reader = csv.reader(io.StringIO(txt))
    rows = [r for r in reader if r]
    if not rows:
        return inst_id, None
    data_row = rows[-1]
    # Header typically: Instance,Author,Affiliation,Date,Solver,Best Objective Value,...
    if len(rows) >= 2:
        header = [h.strip().lower() for h in rows[0]]
        for col_idx, col_name in enumerate(header):
            if "objective" in col_name or "best" in col_name:
                try:
                    return inst_id, int(float(data_row[col_idx].strip()))
                except (ValueError, IndexError):
                    pass
    if len(data_row) > 5:
        try:
            return inst_id, int(float(data_row[5].strip()))
        except ValueError:
            pass
    return inst_id, None


def main():
    meta_list = fetch_and_strip_instances()
    main_bkv = parse_main_bkv()
    pr95_map = parse_pr95_table()

    inst_ids = [m["id"] for m in meta_list]
    with ThreadPoolExecutor(max_workers=12) as pool:
        pr63_results = dict(pool.map(fetch_single_pr63, inst_ids))

    sota_table = {}
    print(f"Fetched & stripped {len(meta_list)} dense instances. Zero generator fields verified.")
    print(
        f"{'Instance':13s} | {'n':>3s} | {'scale':>8s} | {'main':>5s} | "
        f"{'PR#63':>5s} | {'PR#95':>5s} | {'SOTA':>5s} | {'LB':>4s} | {'runs':>5s}"
    )
    print("-" * 80)

    for m in meta_list:
        iid = m["id"]
        mb = main_bkv.get(iid)
        p63 = pr63_results.get(iid)
        p95_info = pr95_map.get(iid, {})
        p95 = p95_info.get("pr95_bkv")
        candidates = [v for v in (mb, p63, p95) if v is not None]
        true_sota = min(candidates) if candidates else None
        entry = {
            "id": iid,
            "n": m["n"],
            "scale": m["scale"],
            "file": m["file"],
            "raw_file": m["raw_file"],
            "key": m["key"],
            "main_bkv": mb,
            "pr63_bkv": p63,
            "pr95_bkv": p95,
            "pr95_runs": p95_info.get("pr95_runs"),
            "pr95_mean": p95_info.get("pr95_mean"),
            "true_sota": true_sota,
            "lb": p95_info.get("lb"),
        }
        sota_table[iid] = entry
        mb_s = str(mb) if mb is not None else "-"
        p63_s = str(p63) if p63 is not None else "-"
        p95_s = str(p95) if p95 is not None else "-"
        ts_s = str(true_sota) if true_sota is not None else "-"
        lb_s = str(entry["lb"]) if entry["lb"] is not None else "-"
        runs_s = str(entry["pr95_runs"]) if entry["pr95_runs"] is not None else "-"
        print(
            f"{iid:13s} | {m['n']:3d} | {m['scale']:8d} | {mb_s:>5s} | "
            f"{p63_s:>5s} | {p95_s:>5s} | {ts_s:>5s} | {lb_s:>4s} | {runs_s:>5s}"
        )

    sota_path = os.path.join(BASE_DIR, "sota_table.json")
    with open(sota_path, "w", encoding="utf-8") as f:
        json.dump(sota_table, f, indent=2)
    print(f"\nSaved SOTA table ({len(sota_table)} instances) to {sota_path}")


if __name__ == "__main__":
    main()
