#!/bin/bash
# Repetitions 11-20 for ex17, ex30, ex32, ex36 (registries ex39-ex42), one after another.
# Run from moMST-Crossover-Code in the thesis conda env, Mac on power:
#   caffeinate -i ./run_reps_11_20.sh            # all four (pc_sweep bg long long_hy_xcx)
#   caffeinate -i ./run_reps_11_20.sh pc_sweep bg # only these
# Log per experiment: results/approximations/<registry>.log
set -e
cd "$(dirname "$0")"
EXPS=${@:-pc_sweep bg long long_hy_xcx}
reg() { case $1 in   # macOS bash 3.2: no associative arrays
    pc_sweep) echo ex39_pc_sweep_exact_xor_all_r11_20 ;; bg) echo ex40_bossek_grimme_comparison_r11_20 ;;
    long) echo ex41_long_run_all_instances_r11_20 ;; long_hy_xcx) echo ex42_long_run_hy_xcx_r11_20 ;; esac; }

echo "== reproducibility check: re-run one original job each, compare pf.csv/trajectory.csv (ca. 10 min) =="
if ! python repetitions_11_20_runner_expyrimenter.py check; then
    echo "STOP: current code does not reproduce the original runs (see DIFF above). Do not mix repetitions."; exit 1
fi
echo "== smoke tests (2 generations) =="
for e in $EXPS; do python repetitions_11_20_runner_expyrimenter.py $e --smoke > /dev/null && echo "  $e ok"; done
rm -rf results/smoke

for e in $EXPS; do
    echo "== $e -> $(reg $e)  start $(date '+%a %H:%M')"
    python repetitions_11_20_runner_expyrimenter.py $e > results/approximations/$(reg $e).log 2>&1
    echo "   done $(date '+%a %H:%M'), $(ls results/approximations/$(reg $e)/experiments | wc -l) job folders"
done
echo "ALL DONE. Next: ./analysis_log/ex43_twenty_reps_ast/run_ex43.sh"
