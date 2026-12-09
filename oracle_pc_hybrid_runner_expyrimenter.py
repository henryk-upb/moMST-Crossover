#!/usr/bin/env python
import os
import random
import sys
import time

import pandas as pd

# expyrimenter is a git submodule under external/expyrimenter/ (see
# .gitmodules) -- it is its own top-level "Experiments" package, so it
# needs its own sys.path entry rather than living at the repo root.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "expyrimenter"))
from Experiments.Registry import Registry
from Experiments.Backend import JoblibRunnerBackend, SequentialRunnerBackend

from Graph.Graph import Graph
from EA.Algorithms import NSGA2
from crossover_runner_expyrimenter import setup_initializer, setup_crossover, objective_fun
import pc_sweep_exact_xor_runner_expyrimenter as hybrid_setup

'''
SAMPLED HYBRID WITH A HARD CODED "ORACLE" P_C SCHEDULE (ex38)

HY-UCX-S (UCX-S + USGS-PRE, Mode 1 "either/or", sigma = n/2, as in ex20/ex24),
but p_crossover changes every 10 generations. For the offspring generations
10(k-1)+1, ..., 10k the hybrid uses the p_c that had the best mean rank at
checkpoint 10k in the ex24 p_c sweep (UCX-S, p_c in {0.0, ..., 1.0}, 40 instances,
10 repetitions), separately per instance class. Ties in the mean rank are broken
by the higher mean relative HV, then by the distance to 0.4. Source:
analysis_log/ex24_pc_sweep_sampled_union_all/2026-10-29_210004_ba9c2f5-dirty_pc_anytime/
pc-anytime-sampled-union-all-checkpoint-hv.csv (ranks do not depend on A*).

The schedule is fitted on the same instances and seeds it is run on, so it is an
optimistic upper bound for a p_c schedule per class, not a tuned operator. p_c = 0
or 1 never wins an interval, so the either/or hybrid stays valid in every interval.

Reference: HY-UCX-S with the fixed p_c = 0.4 is job p_crossover = 0.4 of ex24
(same seeds), so no reference runs are needed in this registry.
'''

REGISTRY_PATH = "results/approximations/ex38_oracle_pc_hybrid"
INTERVAL = 10
# best p_c per interval (generations 1-10, 11-20, ..., 91-100) and class, from ex24
SCHEDULES = {
    "CLASS1": [0.9, 0.6, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.3],
    "CLASS2": [0.9, 0.8, 0.5, 0.5, 0.4, 0.5, 0.2, 0.2, 0.4, 0.4],
    "CLASS3": [0.6, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.6],
    "CLASS4": [0.9, 0.5, 0.5, 0.4, 0.2, 0.4, 0.4, 0.4, 0.4, 0.4],
}
CONFIGS = ["HYB-UCX-S-ORACLE"]
MU = 100
LAMBDAA = 100
GENS = 100


def instance_class(path):
    return os.path.basename(path).split("_", 1)[0]


def make_schedule(values):
    # NSGA2 calls the schedule with gen = 0 for the first offspring generation
    def schedule(gen):
        return values[min(gen // INTERVAL, len(values) - 1)]
    return schedule


def make_runner(registry_path, max_gens=None, schedules=None):
    """
    Builds the runner function expyrimenter calls as runner(jobid, params).
    max_gens overrides the generation budget for quick smoke tests; schedules
    replaces SCHEDULES (used for the validation against ex24).
    """
    schedules = schedules or SCHEDULES

    def run_experiment(jobid, params):
        path_to_instance = params["instance"]
        repl = int(params["repl"])

        # --- common random numbers: same seed for repl=k across all configurations (as ex10 to ex24) ---
        random.seed(repl)
        seed = random.randint(1, 1_000_000)
        random.seed(seed)

        graph = Graph.import_grapherator_format(path_to_instance)
        n = graph.get_n()

        gens = max_gens if max_gens is not None else GENS
        max_evals = MU + LAMBDAA * gens

        algorithm = NSGA2(
            mu=MU,
            lambdaa=LAMBDAA,
            initializer=setup_initializer(graph),
            crossover=setup_crossover(graph, "UNION-S", n),
            mutator=hybrid_setup.setup_mutator(graph, n),
            p_crossover=make_schedule(schedules[instance_class(path_to_instance)]),
            objective_fun=objective_fun,
            max_evals=max_evals,
            log_every=10)

        start_time = time.time()
        start_cpu = time.process_time()
        algorithm.run()
        cpu_time = time.process_time() - start_cpu
        total_time = time.time() - start_time

        out_path = os.path.join(registry_path, "experiments", str(jobid))
        os.makedirs(out_path, exist_ok=True)
        algorithm.write_result(out_path, total_time)
        with open(os.path.join(out_path, "cpu_time.csv"), "w") as f:
            f.write(f"{cpu_time}\n")
        with open(os.path.join(out_path, "pc_schedule.csv"), "w") as f:
            f.write("gen,p_crossover\n")
            for g, p in enumerate(algorithm.p_crossover_history, start=1):
                f.write(f"{g},{p}\n")

        return {"runtime": total_time, "cpu_time": cpu_time}

    return run_experiment


def build_registry(registry_path, instances, configs, repls, backend=None):
    reg = Registry(path=registry_path, overwrite=True, backend=backend or SequentialRunnerBackend())
    reg.add_jobs(instance=instances, config=configs, repl=repls)
    return reg


if __name__ == "__main__":
    path_to_instances = "instances/100"
    instances = sorted((os.path.join(path_to_instances, f) for f in os.listdir(path_to_instances)),
                       key=lambda p: (int(p.rsplit("_", 1)[1].split(".")[0]), p))
    repls = list(range(1, 11))

    reg = build_registry(REGISTRY_PATH, instances, CONFIGS, repls,
                         backend=JoblibRunnerBackend(ncores=os.cpu_count() - 1))
    print(reg)

    runner = make_runner(REGISTRY_PATH)
    reg.run(runner, batchsize=3 * (os.cpu_count() - 1))

    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())

    res = reg.get_results(jobids=reg.get_done(), simplify=True)
    print(pd.DataFrame(res).to_string())
