#!/bin/bash
# Repetitions 11-20 for ex03, ex09, ex06, ex07 (registries ex11-ex14), one after another.
# Run in the thesis conda env, Mac on power:
#   caffeinate -i ./runners/ex11_14_run_all.sh            # all four (pc_sweep bg long long_hy_xcx)
#   caffeinate -i ./runners/ex11_14_run_all.sh pc_sweep bg # only these
# Log per experiment: results/approximations/<registry>.log
set -e
cd "$(dirname "$0")/.."   # repository root
EXPS=${@:-pc_sweep bg long long_hy_xcx}
reg() { case $1 in   # macOS bash 3.2: no associative arrays
    pc_sweep) echo ex11_pc_sweep_r11_20 ;; bg) echo ex12_bossek_grimme_comparison_r11_20 ;;
    long) echo ex13_long_run_all_instances_r11_20 ;; long_hy_xcx) echo ex14_long_run_hy_xcx_r11_20 ;; esac; }

echo "== reproducibility check: re-run one original job each, compare pf.csv/trajectory.csv (ca. 10 min) =="
if ! python runners/ex11_14_repetitions_11_20.py check; then
    echo "STOP: current code does not reproduce the original runs (see DIFF above). Do not mix repetitions."; exit 1
fi
echo "== smoke tests (2 generations) =="
for e in $EXPS; do python runners/ex11_14_repetitions_11_20.py $e --smoke > /dev/null && echo "  $e ok"; done
rm -rf results/smoke

for e in $EXPS; do
    echo "== $e -> $(reg $e)  start $(date '+%a %H:%M')"
    python runners/ex11_14_repetitions_11_20.py $e > results/approximations/$(reg $e).log 2>&1
    echo "   done $(date '+%a %H:%M'), $(ls results/approximations/$(reg $e)/experiments | wc -l) job folders"
done
echo "ALL DONE. Next: ./make_thesis_figures.sh"
