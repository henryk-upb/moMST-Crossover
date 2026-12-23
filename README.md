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

All scripts are run from the repository root. Results are written to `results/approximations/<registry>/`.

## Instances

`instances/100/`: 40 complete bi-objective graphs with n = 100 (grapherator), 10 per class C1 to C4.

## Experiments of the thesis

| Registry | Runner | Used in |
|---|---|---|
| ex10 | `pure_cx_vs_usgs_pre_runner_expyrimenter.py` | Ch. 5 (WMW table, Pareto-front approximation) |
| ex17 | `pc_sweep_exact_xor_all_runner_expyrimenter.py` | Ch. 6 and 7 (p_c sweep) |
| ex18 | `sampled_cx_vs_hybrid_runner_expyrimenter.py` | Ch. 9 (sampled CX standalone) |
| ex19 | `hybrid_vs_pure_runtime_runner_expyrimenter.py` | Ch. 5 and 7 |
| ex20 | `sampled_hybrids_runner_expyrimenter.py` | Ch. 9 (sampled hybrids) |
| ex23 | `long_run_hybrids_runner_expyrimenter.py` | Appendix (1000 generations, hybrids) |
| ex26 | `twenty_repetitions_runner_expyrimenter.py` | repetitions 11 to 20 of ex10, ex18, ex19, ex20 |
| ex30 | `bossek_grimme_comparison_runner_expyrimenter.py` | Appendix (all mutation operators of Bossek & Grimme) |
| ex32 | `long_run_all_instances_runner_expyrimenter.py` | Ch. 9 (1000 generations, all instances) |
| ex36 | `long_run_hy_xcx_runner_expyrimenter.py` | Ch. 9 (1000 generations, HY-XCX) |
| ex39 to ex42 | `run_reps_11_20.sh` (`repetitions_11_20_runner_expyrimenter.py`) | repetitions 11 to 20 of ex17, ex30, ex32, ex36 |
| ex44 | `runtime_one_batch_runner_expyrimenter.py` | Ch. 5 runtime figure |
| ex46 | `runtime_ch7_rerun_runner_expyrimenter.py` | Ch. 7 runtime figure |
| ex45 | `runtime_ch9_runner_expyrimenter.py` | Ch. 9 runtime figure |

`crossover_runner_expyrimenter.py`, `operator_comparison_runner_expyrimenter.py` and `pc_sweep_exact_xor_runner_expyrimenter.py` are helper modules (operator and EA setup) imported by the runners.

Every repetition `repl` uses the same seed for all operators: `random.seed(repl)`, then `seed = random.randint(1, 1_000_000)`, then `random.seed(seed)`.

## Analysis

- `make_thesis_figures.sh` merges the repetitions into `results/approximations_20reps/` (`analysis/merge_registries.py`) and creates all hypervolume figures and WMW tables of Ch. 5, 7, 9 and the appendix.
- Runtime figures: `analysis/ex44_runtime_times.py`, `ex45_runtime_times.py`, `ex46_runtime_times.py`, then `analysis/plot_runtime_by_class.py --ratio-table`.
- Further figures: `analysis/plot_reference_front.py` (A* per class), `analysis/make_thesis_figures_operators.py` (Pareto-front approximation), `analysis/plot_pf_over_generations.py` (fronts over generations), `analysis/plot_bg_mutation_only.py` (appendix), `analysis/analyze_progress_and_runtime.py` on ex23 (long runs of the hybrids).

## Reference front A*

The relative hypervolume uses the best known front A* of each instance and the reference point derived from it. Both are included in `data/reference_fronts_ast_20reps/` (`reference_fronts.csv`, `reference_points.csv`). A* was built with `analysis/reference_fronts.py` from all runs listed in `registries.txt`, which also includes preliminary runs that are not part of the thesis. The analysis scripts read it via `REFERENCE_FRONTS_DIR=data/reference_fronts_ast_20reps`.
