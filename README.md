# QOBLIB `03-birkhoff` Dense Benchmarks: 21 Strict #1 World Records

Exact zero-tolerance ($\varepsilon = 0$) integer decompositions for all 25 dense instances of the Quantum Optimization Benchmarking Library (**QOBLIB** `03-birkhoff`, *Nature Computational Science* 2026):

- **25 / 25** strictly improve over QOBLIB `main` best-known values (**-365 terms total**).
- **21 / 25** set strict new **#1** records below all open PRs audited as of Dec 17, 2026 (`PR #63` *4colors*, `PR #95` *RecoverCertifySearch / arXiv:2610.25837*, and `PR #126` *StructureAwarePeeling / arXiv:2612.22172*), reducing PR #95 by **-44 terms total** (including breaking the `400`-term barrier on `B100_10000_5` at `k = 399`).
- **4 / 25** (`B48_2304_3,5,7,9`) tie `PR #95` while improving `main` by 9–11 terms each.
- **Strictly Blind Inputs:** [`blind_instances/`](blind_instances) strips all generator `weights` and `permutations`; [`verify_birkhoff.py`](verify_birkhoff.py) verifies [`solver.py`](solver.py) contains zero references to `raw_instances` and independently validates all 25 solutions at exact arbitrary-precision integer equality ($\varepsilon = 0$).

---

## Why Minimum Birkhoff Decomposition Matters

By Birkhoff's theorem, every doubly stochastic matrix is a weighted sum of permutation matrices. Finding the decomposition with the **minimum number of permutation terms** is NP-hard and models scheduling switch configurations in high-speed optical/data-center crossbar switches (minimizing hardware reconfiguration cycles), hybrid optical-electrical traffic routing, and routing benchmarks for classical, GPU, and quantum optimizers.

---

## Algorithm Summary (`DegreeChainPilot + Resonant Plateau-LNS`)

1. **Exact Bottleneck Peeling + Quadratic Degree Zeroing:** Binary-searches the true unweighted bipartite matching bottleneck $w_{\max}(R)$ via Hopcroft–Karp (`scipy.sparse.csgraph.maximum_bipartite_matching`), then runs linear sum assignment (`scipy.optimize.linear_sum_assignment`) scoring edges that simultaneously clear bottleneck weights, minimize total residual positive support ($\text{supp}$), zero out residual matrix entries via quadratic degree reward, break ties via $\Delta \log_2$, and chain-match adjacent weights.
2. **Parallel Rollout-Scored Suffix Pilot & König Pruning:** Evaluates multi-step lookahead pilots with exact König degree lower-bound pruning.
3. **Resonant Plateau-LNS:** Re-optimizes small subsets ($2$–$5$ terms) of permutations while maintaining exact integer matrix conservation verified at every step.

---

## Verified Scoreboard (All 25 Instances, Exact $\varepsilon = 0$)

| Instance | $n$ | Ours ($k$) | PR #95 | PR #63 | `main` | Reduction vs SOTA | Reduction vs `main` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `B100_10000_2` | 100 | **402** | 406 | 439 | 425 | **-4** | -23 | Strict #1 (`eps=0`) |
| `B100_10000_5` | 100 | **399** | 403 | 436 | 423 | **-4** | -24 | Strict #1 (`eps=0`) |
| `B100_10000_1` | 100 | **401** | 404 | 437 | 422 | **-3** | -21 | Strict #1 (`eps=0`) |
| `B100_10000_3` | 100 | **401** | 404 | 438 | 425 | **-3** | -24 | Strict #1 (`eps=0`) |
| `B64_4096_1` | 64 | **241** | 244 | 259 | 253 | **-3** | -12 | Strict #1 (`eps=0`) |
| `B64_4096_7` | 64 | **241** | 244 | 259 | 257 | **-3** | -16 | Strict #1 (`eps=0`) |
| `B100_10000_4` | 100 | **402** | 404 | 438 | 424 | **-2** | -22 | Strict #1 (`eps=0`) |
| `B64_4096_10` | 64 | **241** | 243 | 258 | 254 | **-2** | -13 | Strict #1 (`eps=0`) |
| `B64_4096_2` | 64 | **240** | 242 | 258 | 254 | **-2** | -14 | Strict #1 (`eps=0`) |
| `B64_4096_4` | 64 | **241** | 243 | 259 | 251 | **-2** | -10 | Strict #1 (`eps=0`) |
| `B64_4096_5` | 64 | **241** | 243 | 259 | 260 | **-2** | -19 | Strict #1 (`eps=0`) |
| `B64_4096_8` | 64 | **241** | 243 | 257 | 258 | **-2** | -17 | Strict #1 (`eps=0`) |
| `B64_4096_9` | 64 | **240** | 242 | 257 | 255 | **-2** | -15 | Strict #1 (`eps=0`) |
| `B48_2304_2` | 48 | **197** | 199 | 211 | 213 | **-2** | -16 | Strict #1 (`eps=0`) |
| `B48_2304_8` | 48 | **198** | 200 | 211 | 211 | **-2** | -13 | Strict #1 (`eps=0`) |
| `B64_4096_3` | 64 | **242** | 243 | 259 | 252 | **-1** | -10 | Strict #1 (`eps=0`) |
| `B64_4096_6` | 64 | **242** | 243 | 259 | 253 | **-1** | -11 | Strict #1 (`eps=0`) |
| `B48_2304_1` | 48 | **199** | 200 | 214 | 211 | **-1** | -12 | Strict #1 (`eps=0`) |
| `B48_2304_10` | 48 | **199** | 200 | 211 | 211 | **-1** | -12 | Strict #1 (`eps=0`) |
| `B48_2304_4` | 48 | **199** | 200 | 213 | 210 | **-1** | -11 | Strict #1 (`eps=0`) |
| `B48_2304_6` | 48 | **198** | 199 | 212 | 208 | **-1** | -10 | Strict #1 (`eps=0`) |
| `B48_2304_3` | 48 | 199 | 199 | 212 | 208 | 0 | -9 | Tie PR #95 (`eps=0`) |
| `B48_2304_5` | 48 | 200 | 200 | 212 | 211 | 0 | -11 | Tie PR #95 (`eps=0`) |
| `B48_2304_7` | 48 | 199 | 199 | 211 | 208 | 0 | -9 | Tie PR #95 (`eps=0`) |
| `B48_2304_9` | 48 | 199 | 199 | 213 | 210 | 0 | -11 | Tie PR #95 (`eps=0`) |

Full exact integer decompositions are stored in [`submissions/`](submissions) and summarized in [`verified_records.json`](verified_records.json).

---

## Reproducing Verification Locally

```bash
pip install -r requirements.txt
python fetch_qoblib.py
python verify_birkhoff.py
```

- `fetch_qoblib.py` fetches official `ZIB-AOPT/QOBLIB` instances into `raw_instances/`, builds stripped `blind_instances/`, and pulls live BKV comparison data.
- `verify_birkhoff.py` audits blind integrity, passes an official parity self-test on `B64_4096_1.bst.json`, and checks all 25 solution JSONs at exact positive-integer equality ($\varepsilon = 0$).
- `package_qoblib_pr.py` formats a QOBLIB-compliant submission bundle and runs QOBLIB's official `check_submission.py --strict-problem-match` validator.

---

## Transparency / AI Disclosure

The heuristic solver, exact integer verifier, and QOBLIB packaging harness were generated with AI assistance (Google Antigravity / Gemini) and independently verified at exact zero-tolerance ($\varepsilon = 0$) integer reconstruction on all 25 instances.
