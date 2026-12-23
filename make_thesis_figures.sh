#!/bin/bash
# Every HV based thesis figure and WMW table with
#   (1) 20 repetitions per instance everywhere (merged registries, analysis/data_merge_registries.py)
#   (2) the A* reference point: nadir of A* + (nadir - ideal)/99 (Ishibuchi et al. 2018)
# A* is read from data/reference_fronts_ast_20reps. Includes Fig. 9.5 (ex06 + ex07) and the runtime bar charts.
# Run from the repository root after all runners (see README.md). Output: figures/thesis/thesis_figures/
set -e
cd "$(dirname "$0")"

python3 analysis/data_merge_registries.py
# A* of the thesis is shipped in data/reference_fronts_ast_20reps. It was built with
#   REF_MODE=ast python3 analysis/data_reference_fronts.py --ref-mode ast --out results/reference_fronts_ast_20reps
# over the registries listed in data/reference_fronts_ast_20reps/registries.txt (incl. runs outside the thesis).

export REFERENCE_FRONTS_DIR=data/reference_fronts_ast_20reps
R=results/approximations_20reps
O=figures/thesis/thesis_figures
A=analysis_log/thesis_figures
N="20 repetitions, A* reference point (nadir of A* + (nadir - ideal)/99)"

# Ch5: rel. HV progress / ranks, runtime, WMW table (ex01 / ex02, 20 reps)
python3 analysis/fig_progress_and_runtime.py $R/ex02_20reps --only UNION,INTER,XOR,USGS-PRE \
    --prefix pure-cx-vs-usgs-pre --out $O/ch5_pure_cx --archive-dir $A --note "$N"
python3 analysis/stats_wilcoxon_per_instance.py $R/ex01_20reps --order UNION INTER XOR USGS-PRE \
    --prefix pure-cx-vs-usgs-pre --out $O/ch5_pure_cx --archive-dir $A --note "$N"
python3 analysis/fig_runtime_by_class.py $O/ch5_pure_cx/pure-cx-vs-usgs-pre-times.csv --experiment thesis_figures \
    --prefix pure-cx-vs-usgs-pre --ratio-table --archive-dir $A --note "$N"

# Ch7: p_c sweep (ex03, 20 reps), rank and rel. HV progress, runtime, WMW table (ex02, 20 reps)
python3 analysis/data_pc_sweep.py $R/ex03_20reps --out $O/ch7_hybrid/pc_sweep --archive-dir $A --note "$N"
python3 analysis/fig_pc_sweep.py $O/ch7_hybrid/pc_sweep/ex03_20reps \
    --prefix pc-sweep-exact-xor-all --out $O/ch7_hybrid --archive-dir $A --note "$N"
python3 analysis/fig_pc_anytime.py $R/ex03_20reps --prefix pc-anytime-exact-xor-all \
    --out $O/ch7_hybrid --archive-dir $A --note "$N"
python3 analysis/fig_progress_and_runtime.py $R/ex02_20reps --prefix hybrid-vs-pure \
    --out $O/ch7_hybrid --archive-dir $A --note "$N"
python3 analysis/stats_wilcoxon_per_instance.py $R/ex02_20reps --order UNION INTER XOR USGS-PRE HYB-XCX \
    --rename HYBRID-0.4=HYB-XCX --prefix hybrid-vs-pure --out $O/ch7_hybrid --archive-dir $A --note "$N"
# Table 7.1: USGS-PRE vs HY-XCX only (Holm over these two), C1/C2 next to C3/C4
python3 analysis/stats_wilcoxon_per_instance.py $R/ex02_20reps --order USGS-PRE HYB-XCX --side-by-side \
    --rename HYBRID-0.4=HYB-XCX --prefix hybrid-vs-pure --out $O/ch7_hybrid_2ops_sbs --archive-dir $A --note "$N"
python3 analysis/fig_runtime_by_class.py $O/ch7_hybrid/hybrid-vs-pure-times.csv --experiment thesis_figures \
    --prefix hybrid-vs-pure --ratio-table --archive-dir $A --note "$N"

# Ch9: boxplots and rank progress (ex04, ex05), WMW table (ex05), runtime, long runs Fig. 9.5 (ex06 + ex07)
python3 analysis/fig_progress_and_runtime.py $R/ex04_20reps --prefix sampled-cx-vs-hybrid --boxplot-ylim auto \
    --out $O/ch9_sampled --archive-dir $A --note "$N"
python3 analysis/fig_progress_and_runtime.py $R/ex05_20reps --algo-col config \
    --only HYB-UCX-S,HYB-XCX-S,HYB-XCX,USGS-PRE --prefix hy-s-vs-hy --boxplot-ylim auto --out $O/ch9_sampled --archive-dir $A --note "$N"
# Fig. 9.3: same boxplots zoomed in per class (axis spans the whiskers, not up to 100 %)
python3 analysis/fig_progress_and_runtime.py $R/ex05_20reps --algo-col config \
    --only HYB-UCX-S,HYB-XCX-S,HYB-XCX,USGS-PRE --prefix hy-s-vs-hy --boxplot-ylim tight \
    --out $O/ch9_sampled/boxplot_tight --archive-dir $A --note "$N, Fig. 9.3: boxplot axis zoomed to the whiskers"
python3 analysis/stats_wilcoxon_per_instance.py $R/ex05_20reps --algo-col config \
    --order HYB-UCX-S HYB-XCX-S HYB-XCX USGS-PRE --prefix hy-s-vs-hy --out $O/ch9_sampled --archive-dir $A --note "$N"
python3 analysis/fig_runtime_by_class.py $O/ch9_sampled/hy-s-vs-hy-times.csv --experiment thesis_figures \
    --prefix hy-s-vs-hy-usgs --ratio-table --archive-dir $A --note "$N"
python3 analysis/fig_progress_and_runtime.py $R/ex06_20reps --algo-col config --extra-registry $R/ex07_20reps \
    --extra-new --start-gen 100 --boxplot-ylim auto --prefix long-run-all --out $O/ch9_sampled/long_run \
    --archive-dir $A --note "$N"
# Fig. 9.5: same boxplots zoomed in per class (axis spans the whiskers, not up to 100 %)
python3 analysis/fig_progress_and_runtime.py $R/ex06_20reps --algo-col config --extra-registry $R/ex07_20reps \
    --extra-new --start-gen 100 --boxplot-ylim tight --prefix long-run-all --out $O/ch9_sampled/long_run/boxplot_tight \
    --archive-dir $A --note "$N, Fig. 9.5: boxplot axis zoomed to the whiskers"

# Appendix: Bossek & Grimme comparison (ex09, 20 reps)
python3 analysis/fig_progress_and_runtime.py $R/ex09_20reps --algo-col config --prefix bg-comparison \
    --out $O/appendix/bg_comparison --archive-dir $A --note "$N"
python3 analysis/stats_wilcoxon_per_instance.py $R/ex09_20reps --algo-col config \
    --order HYB-UCX-S XCX-S UCX USGS-PRE USGS-F USGS IF-G IF-L SGS EX RW --prefix bg-comparison \
    --out $O/appendix/bg_comparison/wmw --archive-dir $A --note "$N"
python3 analysis/fig_bg_comparison.py --base $O/appendix/bg_comparison --archive-dir $A
# Appendix: Fig. 9.1 zoomed, without XCX
python3 analysis/fig_progress_and_runtime.py $R/ex04_20reps --only UNION-S,INTER-S,XOR-S,USGS-PRE,HYBRID-0.4 \
    --prefix sampled-cx-vs-hybrid --boxplot-ylim tight --out $O/ch9_sampled/boxplot_tight_no_xcx --archive-dir $A --note "$N"
echo ALL DONE
