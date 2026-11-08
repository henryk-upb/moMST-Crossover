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
from crossover_runner_expyrimenter import setup_initializer, objective_fun
import pc_sweep_exact_xor_runner_expyrimenter as hybrid_setup

'''
HYBRID WITH A DECAYING CROSSOVER PROBABILITY

Exact XCX + USGS-PRE in Mode 1 ("either/or"), with p_crossover decreasing
exponentially over the generations of a run instead of a fixed value:

    p_c(t) = max(P_MIN, P_START * r^t),   r = (P_MIN / P_START)^(1 / T_MIN)

with t = 0 for the first offspring generation, i.e. p_c starts at P_START = 0.8
and reaches the minimum P_MIN = 0.2 at generation T_MIN = 40, where it stays.
The values follow the anytime sweep (ex17): the best p_c was 0.6-0.8 after 10
generations and settled at 0.2-0.3 from about generation 30-50.

Reference in the same registry: HYB-XCX with the fixed p_crossover = 0.4
(identical to ex17/ex19/ex20). All 40 instances, 10 repetitions, same seeds.
Every job additionally writes the CPU time (cpu_time.csv) and the p_c value
used in every generation (pc_schedule.csv).
'''

REGISTRY_PATH = "results/approximations/ex21_decay_hybrid"
P_START, P_MIN, T_MIN = 0.8, 0.2, 40
FIXED_PC = 0.4
CONFIGS = ["HYB-XCX-DECAY", "HYB-XCX"]
MU = 100
LAMBDAA = 100
GENS = 100


def decay_schedule(gen):
    r = (P_MIN / P_START) ** (1.0 / T_MIN)
    return max(P_MIN, P_START * r ** gen)


def make_runner(registry_path, max_gens=None):
    """
    Builds the runner function expyrimenter calls as runner(jobid, params).
    max_gens overrides the generation budget for quick smoke tests.
    """

    def run_experiment(jobid, params):
        path_to_instance = params["instance"]
        config = params["config"]
        repl = int(params["repl"])

        # --- common random numbers: same seed for repl=k across all configurations (as ex10/ex17/ex19) ---
        random.seed(repl)
        seed = random.randint(1, 1_000_000)
        random.seed(seed)

        graph = Graph.import_grapherator_format(path_to_instance)
        n = graph.get_n()

        gens = max_gens if max_gens is not None else GENS
        max_evals = MU + LAMBDAA * gens

        pc = decay_schedule if config == "HYB-XCX-DECAY" else FIXED_PC
        algorithm = NSGA2(
            mu=MU,
            lambdaa=LAMBDAA,
            initializer=setup_initializer(graph),
            crossover=hybrid_setup.setup_crossover(graph, n),
            mutator=hybrid_setup.setup_mutator(graph, n),
            p_crossover=pc,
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
        if algorithm.p_crossover_history:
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
