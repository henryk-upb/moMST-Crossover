# GK-Based Crossover for the moMST Problem

Code and instances for the bachelor thesis "Generalized-Kruskal Based Crossover for the Multi-Objective Minimum Spanning Tree Problem" (Henry Kroll, Paderborn University, 2026).

The graph classes, the NSGA-II and the mutation operators come from the codebase of Bossek & Grimme ("Generalised Kruskal Mutation for the Multi-Objective Minimum Spanning Tree Problem", GECCO 2024). The crossover operators UCX, ICX, XCX, their sampled variants and the hybrid operator were added for the thesis (`EA/Operators.py`).

## Setup

```
git submodule update --init          # external/expyrimenter (experiment registry)
conda env create -f environment.yml
conda activate MST-codebase
pytest                               # unit tests
```

All scripts are run from the repository root, e.g. `python runners/ex01_pure_cx_vs_usgs_pre.py`. Results are written to `results/approximations/<registry>/`.

## Instances

`instances/100/`: 40 complete bi-objective graphs with n = 100 (grapherator), 10 per class C1 to C4.

## Experiments of the thesis

| Registry | Runner in `runners/` | Used in |
|---|---|---|
| ex01 | `ex01_pure_cx_vs_usgs_pre.py` | Ch. 5 (WMW table, Pareto-front approximation) |
| ex02 | `ex02_hybrid_vs_pure.py` | Ch. 5 and 7 |
| ex03 | `ex03_pc_sweep.py` | Ch. 6 and 7 (p_c sweep) |
| ex04 | `ex04_sampled_cx_vs_hybrid.py` | Ch. 9 (sampled CX standalone) |
| ex05 | `ex05_sampled_hybrids.py` | Ch. 9 (sampled hybrids) |
| ex06 | `ex06_long_run_all_instances.py` | Ch. 9 (1000 generations, all instances) |
| ex07 | `ex07_long_run_hy_xcx.py` | Ch. 9 (1000 generations, HY-XCX) |
| ex08 | `ex08_long_run_hybrids.py` | Appendix (1000 generations, hybrids) |
| ex09 | `ex09_bossek_grimme_comparison.py` | Appendix (all mutation operators of Bossek & Grimme) |
| ex10 | `ex10_repetitions_11_20.py` | repetitions 11 to 20 of ex01, ex02, ex04, ex05 |
| ex11 to ex14 | `ex11_14_run_all.sh` (`ex11_14_repetitions_11_20.py`) | repetitions 11 to 20 of ex03, ex06, ex07, ex09 |
| ex15 | `ex15_runtime_ch5.py` | Ch. 5 runtime figure |
| ex16 | `ex16_runtime_ch7.py` | Ch. 7 runtime figure |
| ex17 | `ex17_runtime_ch9.py` | Ch. 9 runtime figure |

`common_crossover.py`, `common_mutation.py` and `common_hybrid.py` are helper modules (operator and EA setup) imported by the runners.

Every repetition `repl` uses the same seed for all operators: `random.seed(repl)`, then `seed = random.randint(1, 1_000_000)`, then `random.seed(seed)`.

## Analysis

The scripts in `analysis/` are named by their role: `data_*` prepare data (merging repetitions, A*, runtimes), `fig_*` create figures, `stats_*` run and render the WMW tests, `lib_*` are shared modules that are only imported.

- `make_thesis_figures.sh` merges the repetitions into `results/approximations_20reps/` (`analysis/data_merge_registries.py`) and creates all hypervolume figures and WMW tables of Ch. 5, 7, 9 and the appendix.
- Runtime figures: `analysis/data_ex15_runtime_times.py`, `data_ex17_runtime_times.py`, `data_ex16_runtime_times.py`, then `analysis/fig_runtime_by_class.py --ratio-table`.
- Further figures: `analysis/fig_reference_front.py` (A* per class), `analysis/fig_operators.py` (Pareto-front approximation), `analysis/fig_pf_over_generations.py` (fronts over generations), `analysis/fig_bg_mutation_only.py` (appendix), `analysis/fig_progress_and_runtime.py` on ex08 (long runs of the hybrids).

## Reference front A*

The relative hypervolume uses the best known front A* of each instance and the reference point derived from it. Both are included in `data/reference_fronts_ast_20reps/` (`reference_fronts.csv`, `reference_points.csv`). A* was built with `analysis/data_reference_fronts.py` from the thesis experiments ex01 to ex14 and from preliminary runs that are not part of this repository, so it cannot be rebuilt from this repository alone. The analysis scripts read it via `REFERENCE_FRONTS_DIR=data/reference_fronts_ast_20reps`.
