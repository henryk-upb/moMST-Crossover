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
SAMPLED HYBRIDS WITH A DECAYING CROSSOVER PROBABILITY

The two best sampled hybrids from ex20 (UCX-S + USGS-PRE and XCX-S + USGS-PRE,
Mode 1 "either/or", sigma = n/2) with p_crossover decreasing exponentially
over the generations of a run, as in ex21 but reaching the minimum later:

    p_c(g) = max(P_MIN, P_START * r^(g-1)),   r = (P_MIN / P_START)^(1 / (G_MIN - 1))

for the offspring generations g = 1, ..., 100 (the numbering of pc_schedule.csv),
i.e. p_c = P_START = 0.8 in generation 1 and p_c = P_MIN = 0.2 from generation
G_MIN = 50 on.

References in the same registry: HYB-UCX-S and HYB-XCX-S with the fixed
p_crossover = 0.4 (identical to ex20). All 40 instances, 10 repetitions, same
seeds as ex10/ex17/ex19/ex20/ex21. Every job additionally writes the CPU time
(cpu_time.csv) and, for the decay configurations, the p_c value used in every
generation (pc_schedule.csv).
'''

REGISTRY_PATH = "results/approximations/ex22_sampled_decay_hybrid"
P_START, P_MIN, G_MIN = 0.8, 0.2, 50
FIXED_PC = 0.4
# configuration -> (sampled crossover in setup_crossover, decaying p_c?)
CONFIGS = {
    "HYB-UCX-S-DECAY": ("UNION-S", True),
    "HYB-XCX-S-DECAY": ("XOR-S", True),
    "HYB-UCX-S": ("UNION-S", False),
    "HYB-XCX-S": ("XOR-S", False),
}
MU = 100
LAMBDAA = 100
GENS = 100


def decay_schedule(gen):
    # NSGA2 calls the schedule with gen = 0 for the first offspring generation
    r = (P_MIN / P_START) ** (1.0 / (G_MIN - 1))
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

        crossover_name, decay = CONFIGS[config]
        algorithm = NSGA2(
            mu=MU,
            lambdaa=LAMBDAA,
            initializer=setup_initializer(graph),
            crossover=setup_crossover(graph, crossover_name, n),
            mutator=hybrid_setup.setup_mutator(graph, n),
            p_crossover=decay_schedule if decay else FIXED_PC,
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

    reg = build_registry(REGISTRY_PATH, instances, list(CONFIGS), repls,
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
