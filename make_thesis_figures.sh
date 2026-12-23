#!/bin/bash
# ex43 (2026-12-09): every HV based thesis figure and WMW table with
#   (1) 20 repetitions per instance everywhere (merged registries, analysis/merge_registries.py)
#   (2) the A* reference point: nadir of A* + (nadir - ideal)/99 (Ishibuchi et al. 2018)
# A* is read from data/reference_fronts_ast_20reps. Includes Fig. 9.5 (ex32 + ex36) and the runtime bar charts.
# Run from the repository root after all runners (see README.md). Output: figures/thesis/ex43_twenty_reps_ast/
set -e
cd "$(dirname "$0")"

python3 analysis/merge_registries.py
# A* of the thesis is shipped in data/reference_fronts_ast_20reps. It was built with
#   REF_MODE=ast python3 analysis/reference_fronts.py --ref-mode ast --out results/reference_fronts_ast_20reps
# over the registries listed in data/reference_fronts_ast_20reps/registries.txt (incl. runs outside the thesis).

export REFERENCE_FRONTS_DIR=data/reference_fronts_ast_20reps
R=results/approximations_20reps
O=figures/thesis/ex43_twenty_reps_ast
A=analysis_log/ex43_twenty_reps_ast
N="20 repetitions, A* reference point (nadir of A* + (nadir - ideal)/99)"

# Ch5: rel. HV progress / ranks, runtime, WMW table (ex10 / ex19, 20 reps)
python3 analysis/analyze_progress_and_runtime.py $R/ex19_20reps --only UNION,INTER,XOR,USGS-PRE \
    --prefix pure-cx-vs-usgs-pre --out $O/ch5_pure_cx --archive-dir $A --note "$N"
python3 analysis/wilcoxon_per_instance.py $R/ex10_20reps --order UNION INTER XOR USGS-PRE \
    --prefix pure-cx-vs-usgs-pre --out $O/ch5_pure_cx --archive-dir $A --note "$N"
python3 analysis/plot_runtime_by_class.py $O/ch5_pure_cx/pure-cx-vs-usgs-pre-times.csv --experiment ex43_twenty_reps_ast \
    --prefix pure-cx-vs-usgs-pre --ratio-table --archive-dir $A --note "$N"

# Ch7: p_c sweep (ex17, 20 reps), rank and rel. HV progress, runtime, WMW table (ex19, 20 reps)
python3 analysis/analyze_pc_sweep.py $R/ex17_20reps --out $O/ch7_hybrid/pc_sweep --archive-dir $A --note "$N"
python3 analysis/make_thesis_figures_pc_sweep.py $O/ch7_hybrid/pc_sweep/ex17_20reps \
    --prefix pc-sweep-exact-xor-all --out $O/ch7_hybrid --archive-dir $A --note "$N"
python3 analysis/analyze_pc_anytime.py $R/ex17_20reps --prefix pc-anytime-exact-xor-all \
    --out $O/ch7_hybrid --archive-dir $A --note "$N"
python3 analysis/analyze_progress_and_runtime.py $R/ex19_20reps --prefix hybrid-vs-pure \
    --out $O/ch7_hybrid --archive-dir $A --note "$N"
python3 analysis/wilcoxon_per_instance.py $R/ex19_20reps --order UNION INTER XOR USGS-PRE HYB-XCX \
    --rename HYBRID-0.4=HYB-XCX --prefix hybrid-vs-pure --out $O/ch7_hybrid --archive-dir $A --note "$N"
# Table 7.1: USGS-PRE vs HY-XCX only (Holm over these two), C1/C2 next to C3/C4
python3 analysis/wilcoxon_per_instance.py $R/ex19_20reps --order USGS-PRE HYB-XCX --side-by-side \
    --rename HYBRID-0.4=HYB-XCX --prefix hybrid-vs-pure --out $O/ch7_hybrid_2ops_sbs --archive-dir $A --note "$N"
python3 analysis/plot_runtime_by_class.py $O/ch7_hybrid/hybrid-vs-pure-times.csv --experiment ex43_twenty_reps_ast \
    --prefix hybrid-vs-pure --ratio-table --archive-dir $A --note "$N"

# Ch9: boxplots and rank progress (ex18, ex20), WMW table (ex20), runtime, long runs Fig. 9.5 (ex32 + ex36)
python3 analysis/analyze_progress_and_runtime.py $R/ex18_20reps --prefix sampled-cx-vs-hybrid --boxplot-ylim auto \
    --out $O/ch9_sampled --archive-dir $A --note "$N"
python3 analysis/analyze_progress_and_runtime.py $R/ex20_20reps --algo-col config \
    --only HYB-UCX-S,HYB-XCX-S,HYB-XCX,USGS-PRE --prefix hy-s-vs-hy --boxplot-ylim auto --out $O/ch9_sampled --archive-dir $A --note "$N"
# Fig. 9.3: same boxplots zoomed in per class (axis spans the whiskers, not up to 100 %)
python3 analysis/analyze_progress_and_runtime.py $R/ex20_20reps --algo-col config \
    --only HYB-UCX-S,HYB-XCX-S,HYB-XCX,USGS-PRE --prefix hy-s-vs-hy --boxplot-ylim tight \
    --out $O/ch9_sampled/boxplot_tight --archive-dir $A --note "$N, Fig. 9.3: boxplot axis zoomed to the whiskers"
python3 analysis/wilcoxon_per_instance.py $R/ex20_20reps --algo-col config \
    --order HYB-UCX-S HYB-XCX-S HYB-XCX USGS-PRE --prefix hy-s-vs-hy --out $O/ch9_sampled --archive-dir $A --note "$N"
python3 analysis/plot_runtime_by_class.py $O/ch9_sampled/hy-s-vs-hy-times.csv --experiment ex43_twenty_reps_ast \
    --prefix hy-s-vs-hy-usgs --ratio-table --archive-dir $A --note "$N"
python3 analysis/analyze_progress_and_runtime.py $R/ex32_20reps --algo-col config --extra-registry $R/ex36_20reps \
    --extra-new --start-gen 100 --boxplot-ylim auto --prefix long-run-all --out $O/ch9_sampled/long_run \
    --archive-dir $A --note "$N"
# Fig. 9.5: same boxplots zoomed in per class (axis spans the whiskers, not up to 100 %)
python3 analysis/analyze_progress_and_runtime.py $R/ex32_20reps --algo-col config --extra-registry $R/ex36_20reps \
    --extra-new --start-gen 100 --boxplot-ylim tight --prefix long-run-all --out $O/ch9_sampled/long_run/boxplot_tight \
    --archive-dir $A --note "$N, Fig. 9.5: boxplot axis zoomed to the whiskers"

# Appendix: Bossek & Grimme comparison (ex30, 20 reps)
python3 analysis/analyze_progress_and_runtime.py $R/ex30_20reps --algo-col config --prefix bg-comparison \
    --out $O/appendix/bg_comparison --archive-dir $A --note "$N"
python3 analysis/wilcoxon_per_instance.py $R/ex30_20reps --algo-col config \
    --order HYB-UCX-S XCX-S UCX USGS-PRE USGS-F USGS IF-G IF-L SGS EX RW --prefix bg-comparison \
    --out $O/appendix/bg_comparison/wmw --archive-dir $A --note "$N"
python3 analysis/plot_bg_comparison.py --base $O/appendix/bg_comparison --archive-dir $A
# Appendix: Fig. 9.1 zoomed, without XCX
python3 analysis/analyze_progress_and_runtime.py $R/ex18_20reps --only UNION-S,INTER-S,XOR-S,USGS-PRE,HYBRID-0.4 \
    --prefix sampled-cx-vs-hybrid --boxplot-ylim tight --out $O/ch9_sampled/boxplot_tight_no_xcx --archive-dir $A --note "$N"
echo ALL DONE
