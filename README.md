# GK-Based Crossover for the Multi-Objective Minimum Spanning Tree Problem

Code, instances and reference data for the paper

> <authors>, "<paper title>," in <venue, year>.

The paper introduces crossover operators for the bi-objective minimum spanning tree (moMST) problem that are built on the Generalised Kruskal (GK) framework. UCX, ICX and XCX build the offspring from the union, the intersection and the symmetric difference of both parental edge sets. Their sampled variants UCX-S, ICX-S and XCX-S also add edges sampled from the graph. A hybrid operator combines crossover with the GK-based mutation USGS-PRE. All operators are evaluated within NSGA-II. The experiments were carried out as part of the bachelor thesis of Henry Kroll (Paderborn University, 2026).

The graph classes, the NSGA-II and the mutation operators come from the codebase of Bossek & Grimme ("Generalised Kruskal Mutation for the Multi-Objective Minimum Spanning Tree Problem", GECCO 2024). The crossover operators and the hybrid operator are in `EA/Operators.py`.

## Setup

```
git submodule update --init
conda env create -f environment.yml
conda activate MST-codebase
pytest
```

`external/expyrimenter` is the experiment registry used by all runners. Run a runner with e.g. `python runners/ex01_pure_cx_vs_usgs_pre.py`. Runners switch to the repository root themselves, so they work from any working directory; the analysis scripts and `make_figures.sh` are run from the repository root. Results are written to `results/approximations/<registry>/`.

## Instances

`instances/100/`: 40 complete bi-objective graphs with n = 100 (grapherator), 10 per class C1 to C4 (uncorrelated, concave, strongly negatively correlated, strongly positively correlated).

## Experiments

Unless stated otherwise, every experiment runs on all 40 instances with 20 repetitions per configuration and instance, using NSGA-II with mu = lambda = 100 and 100 generations. Every repetition `repl` uses the same seed for all operators: `random.seed(repl)`, then `seed = random.randint(1, 1_000_000)`, then `random.seed(seed)`.

| Registry | Runner in `runners/` | Content |
|---|---|---|
| ex01 | `ex01_pure_cx_vs_usgs_pre.py` | pure crossover (UCX, ICX, XCX) vs. USGS-PRE |
| ex02 | `ex02_hybrid_vs_pure.py` | hybrid HY-XCX vs. its components |
| ex03 | `ex03_pc_sweep.py` | crossover probability p_c from 0.0 to 1.0 in the hybrid |
| ex04 | `ex04_sampled_cx_vs_hybrid.py` | pure sampled crossover vs. USGS-PRE and HY-XCX |
| ex05 | `ex05_sampled_hybrids.py` | sampled hybrids HY-UCX-S and HY-XCX-S vs. HY-XCX and USGS-PRE |
| ex06 | `ex06_long_run_all_instances.py` | 1000 generations: sampled hybrids and USGS-PRE |
| ex07 | `ex07_long_run_hy_xcx.py` | 1000 generations: HY-XCX |
| ex08 | `ex08_long_run_hybrids.py` | 1000 generations on one instance per class, 10 repetitions |
| ex09 | `ex09_bossek_grimme_comparison.py` | all mutation operators of Bossek & Grimme vs. UCX, XCX-S and HY-UCX-S |
| ex10 | `ex10_runtime_pure_cx.py` | CPU time: pure crossover vs. USGS-PRE |
| ex11 | `ex11_runtime_hybrid.py` | CPU time: hybrid vs. its components |
| ex12 | `ex12_runtime_sampled_hybrids.py` | CPU time: sampled hybrids |

`common_crossover.py`, `common_mutation.py`, `common_hybrid.py` and `common_runtime.py` are helper modules (operator and EA setup) imported by the runners.

## Analysis

The scripts in `analysis/` are named by their role:
- `data_*` prepare data (A*, runtimes).
- `fig_*` create figures.
- `stats_*` run and render the one-sided Wilcoxon-Mann-Whitney tests (Holm correction per instance, alpha = 0.05).
- `lib_*` are shared modules that are only imported.

What creates which figures:
- `make_figures.sh` creates all hypervolume figures and WMW tables from ex01 to ex07 and ex09.
- Runtime figures: `analysis/data_ex10_runtime_times.py`, `data_ex11_runtime_times.py`, `data_ex12_runtime_times.py`, then `analysis/fig_runtime_by_class.py --ratio-table`.
- Further figures: `analysis/fig_reference_front.py` (A* per class), `analysis/fig_operators.py` (Pareto-front approximation), `analysis/fig_pf_over_generations.py` (fronts over generations), `analysis/fig_bg_mutation_only.py` (mutation operators of Bossek & Grimme), `analysis/fig_progress_and_runtime.py` on ex08 (long runs on one instance per class).

## Reference front A*

The relative hypervolume uses the best known front A* of each instance and the reference point derived from it. Both are included in `data/reference_fronts_ast_20reps/` (`reference_fronts.csv`, `reference_points.csv`). A* was built with `analysis/data_reference_fronts.py` from ex01 to ex09 and from preliminary runs that are not part of this repository, so it cannot be rebuilt from this repository alone. The analysis scripts read it by default; the environment variable `REFERENCE_FRONTS_DIR` selects another reference. A rebuild with `data_reference_fronts.py` writes to `results/reference_fronts/` (or `--out`) and never overwrites `data/`.
