# Archive

Scripts that are no longer needed for the thesis figures and tables, moved here on 2026-11-30
to keep the main folder small. Nothing was changed inside the files.

- `runners/`: experiment runners of the pre-thesis phase (ex04, ex06, ex08, ex09) and of the
  side experiments that have no figure in the thesis (ex11, ex13 to ex16, ex21, ex22, ex25,
  ex27 to ex29), plus one-off helpers (`extend_registry.py`, `resume_registry.py`,
  `visualize_pareto_progress.py`, `testOperators.py`).
  The results of ex10 to ex29 are still part of the reference front A*
  (`analysis/reference_fronts.py`), so `results/approximations/` keeps them.
- `analysis/`: analysis scripts whose output is not used in the thesis.
- `test/`: the test of `analyze_wilcoxon.py`.

The scripts still import the shared helpers from the main folder. To run one, start it from
the project root, for example:

    PYTHONPATH=.:analysis python archive/runners/decay_hybrid_runner_expyrimenter.py

See `analysis_log/RUN_HISTORY.md` for what each experiment did.
