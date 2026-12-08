# HPPSO Round 2 Major Revision — Reproduction Guide (`v2.0-major-revision`)

This document specifies exact software versions, hardware/threading settings, cryptographic verification, and end-to-end reproduction commands for the **Round 2 Major Revision** of *Human-Inspired Search-Control Profiles in Particle Swarm Optimization* (*Nature Scientific Reports*).

---

## 1. Reference Environment & Versioning

- **Git Branch & Release Tag:** `revision/major-r2` (`v2.0-major-revision`)
- **Python Version:** `3.12.14`
- **Verified Revision 2 Lockfile:** [requirements_r2_lock.txt](requirements_r2_lock.txt) (`numpy==2.3.5`, `scipy==1.18.1`, `pandas==3.0.1`, `scikit-learn==1.7.2`, `matplotlib==3.11.2`, `PyYAML==6.0.3`, `minionpy==1.9.1`). *(Note: `uv.lock` preserves the original Round 1 baseline snapshot; `requirements_r2_lock.txt` is the exact pinned Revision 2 runtime closure.)*
- **Reference Hardware / BLAS Threading:** Intel Core i7-14650HX (16 physical cores / 24 threads), 15.7 GB RAM, Windows 11, **single-threaded BLAS enforced** (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`). Multi-worker runners spawn independent OS processes pinned to single-threaded BLAS; `EXP-12` wall-clock matching executes strictly sequentially (`1` process, `1` BLAS thread).
- **Read-Only Archive Preservation:** Original Round 1 submission results remain untouched inside `paper_results/`. All Round 2 scripts, configs, raw outputs, statistical summaries, programmatic LaTeX tables, and publication figures reside strictly under `scripts_r2/`, `configs_r2/`, and `results_r2/`.

---

## 2. Clean-Room Installation

```bash
python -m venv .venv_r2
# Windows PowerShell: .\.venv_r2\Scripts\Activate.ps1
# Linux/macOS:        source .venv_r2/bin/activate
pip install -r requirements_r2_lock.txt
pip install --no-deps -e .
```

---

## 3. Fast Integrity, Regeneration & Test Verification (~2 minutes)

Run these commands after clean-room installation to verify every repository invariant, SHA-256 checksum, unit test (all `106` tests), statistical summary, and byte-identical programmatic `.tex` table generation:

```powershell
# 1. Verify cryptographic checksums of all committed Revision 2 deliverables
python -c "import hashlib, pathlib; root=pathlib.Path('.'); [assert_eq := (hashlib.sha256((root/p).read_bytes()).hexdigest()==h) or (_ for _ in ()).throw(AssertionError(p)) for h,p in (line.split() for line in pathlib.Path('results_r2/SHA256SUMS.txt').read_text().splitlines() if line.strip())]; print('SHA256SUMS OK')"

# 2. Run full test suite (106 unit/integration/statistical/plotting tests)
python -m unittest discover -s tests -q

# 3. Verify Phase 1 + Phase 2 + Phase 3 data invariants (zero NaNs, 100% shared X0, T18!=T20, NN isolation)
python scripts_r2/verify_results.py

# 4. Regenerate programmatic Phase 3 LaTeX tables & publication figures directly from results_r2/
python scripts_r2/stats_pipeline.py
python scripts_r2/build_tables_r2.py
python scripts_r2/build_figures_r2.py
```

---

## 4. Complete From-Scratch Experimental Reproduction

> **Warning:** Full from-scratch execution of Phases 1–2 across all 100,000+ paired runs takes ~11–13 hours on a 16-core CPU. All Phase 2 runners write atomic per-block CSV checkpoints and automatically resume cleanly if interrupted.

```powershell
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:NUMEXPR_NUM_THREADS="1"

# Pre-cache OpenML + scikit-learn datasets (once)
python scripts_r2/cache_openml_datasets.py

# Phase 1: Mechanistic Controls (EXP-01, EXP-02, EXP-03), Shift-Invariant Factorial (EXP-09), & Diversity (EXP-10)
python scripts_r2/run_phase1.py --workers 12
python scripts_r2/verify_phase1.py

# Phase 2A: CEC2011 Fixed-T20 (EXP-08, K=16, N=30) & Disjoint Fair Tuning (EXP-04 CEC2011)
python scripts_r2/run_phase2_cec2011.py --workers 16 --exp exp08 exp04

# Phase 2B: Math Suite (EXP-05a 30D/300D K=15, EXP-05b 1000D, EXP-06a 5-inst, EXP-06b Fixed-Box, EXP-07a/b Scaling, EXP-10 Addendum)
python scripts_r2/run_phase2_math.py --workers 16 --exp exp05a exp05b exp06a exp06b exp07 exp10_add

# Phase 2C: Neural Networks (EXP-11 25-run Repeated CV + Linnerud 5x5 CV, EXP-04 NN Inner-CV Tuning, & Sequential Wall-Clock EXP-12)
python scripts_r2/run_phase2_nn.py --workers 16 --exp exp11 exp04
python scripts_r2/run_phase2_nn.py --exp exp12   # STRICTLY SEQUENTIAL!

# Phase 2 Verification Gate
python scripts_r2/verify_phase2.py

# Phase 3: Unified Stats, 17 LaTeX Tables, 9 Publication Figures & Unified Gate
python scripts_r2/stats_pipeline.py
python scripts_r2/build_tables_r2.py
python scripts_r2/build_figures_r2.py
python scripts_r2/verify_results.py
```

---

## 5. Traceability Matrix (`R2-C1`–`R2-C16`)

| Comment | Experiment / Module | Archived Results (`results_r2/`) | Manuscript Location |
|---|---|---|---|
| **R2-C1** | `EXP-01` (`mechanistic_controls.py`) | `phase1/exp01_runs.csv`, `phase3/stats/exp01_stats.csv` | Sec. 3.2.2 (Eq. 8), Sec. 4.1 (Table 5, Fig. 7A) |
| **R2-C2** | `EXP-02` (`mechanistic_controls.py`) | `phase1/exp02_runs.csv`, `phase3/stats/exp02_stats.csv` | Sec. 4.1 (Table 6, Fig. 7B) |
| **R2-C3** | `EXP-03` (`mechanistic_controls.py`) | `phase1/exp03_runs.csv`, `phase3/stats/exp03_stats.csv` | Sec. 4.1 (Table 7, Fig. 7C) |
| **R2-C4** | `EXP-04` (CEC2011 & NN fair tuning) | `phase2/exp04_cec2011_tuning/`, `phase2/exp04_nn_tuning/` | Sec. 4.2 (Table 9, Fig. 20B) |
| **R2-C5** | `EXP-05a/b`, `EXP-08` (`clpso,apso,hclpso,rci_pso,csa_orig.py`) | `phase2/exp05a_math_30_300d/`, `phase2/exp05b_math_600_1000d/` | Sec. 2.5, Sec. 4.5.1–4.5.2 (Tables 20, 21, 24, 40) |
| **R2-C6** | `EXP-06a/b` (5-inst + Fixed-Box shift) | `phase2/exp06a_multi_instance/`, `phase2/exp06b_shift_diagnostic/` | Sec. 4.5.1 (Table 22, Fig. 18) |
| **R2-C7** | `EXP-07a/b` (fixed $n=100$, fixed `Sep-CMA-ES`) | `phase2/exp07_scaling_controls/`, `phase3/stats/exp07_scaling_stats.csv` | Sec. 4.5.1 (Table 23, Fig. 17) |
| **R2-C8** | `EXP-08` (`cec2011_r2.py` fixed `T20`, $N=30$) | `phase2/exp08_cec2011/`, `phase3/stats/exp08_t18_vs_t20.csv` | Sec. 4.5.2, App. F (Tables 24, 41, Fig. 19) |
| **R2-C9** | `seeding.py`, `stats_r2.py`, `stats_pipeline.py` | All paired CSVs (`x0_sha256` identical per block) | Sec. 3.4 & all result tables |
| **R2-C10** | `EXP-09` (`factorial_r2.py`) | `phase1/exp09_factorial_*.csv`, `phase3/stats/exp09_factorial_stats.csv` | Sec. 4.1 (Table 8, Fig. 8) |
| **R2-C11** | `EXP-10` (`diversity_r2.py` + `exp10_add`) | `phase1/exp10_diversity_summary.csv`, `phase2/exp10_diversity_addendum/` | Sec. 4.4, App. C (Table 10, Fig. 13) |
| **R2-C12** | `EXP-11` (`training_r2.py`, Linnerud $5\times 5$ CV) | `phase2/exp11_nn_cv/`, `phase3/stats/exp11_linnerud_targets.csv` | Sec. 4.5.3, App. F (Tables 31, 42, Fig. 20A) |
| **R2-C13** | `EXP-12` (sequential `OMP_NUM_THREADS=1` GD) | `phase2/exp12_nn_wallclock/`, `phase3/stats/exp12_nn_wallclock_*` | Sec. 4.5.3 (Table 32, Fig. 21) |
| **R2-C14** | `simultaneous_mutation_probability()` | `phase3/stats/r2_c14_mutation_scaling.csv` | Sec. 3.5, App. B (Table 33) |
| **R2-C15** | `REPRODUCE_R2.md`, `requirements_r2_lock.txt`, `SHA256SUMS.txt` | `results_r2/SHA256SUMS.txt`, tag `v2.0-major-revision` | Supp. Materials & Data Availability |
| **R2-C16** | Non-psychological search-control terminology | Synchronized across manuscript & Graphical Abstract | Title, Abstract, Sec. 1–5, Graphical Abstract |
