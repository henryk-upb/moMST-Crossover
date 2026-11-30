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
ADAPTIVE HYBRIDS (NSGA-IIa STYLE)

The hybrids from ex20 (Mode 1 "either/or" + USGS-PRE) with p_crossover adapted
during the run, in the spirit of NSGA-IIa by Nebro et al. (2013): after every
survival selection, the offspring of that generation that made it into the
next population are counted per operator (n_cx, n_mut), and p_c is set from
their credit, clipped to [P_MIN, 1 - P_MIN] = [0.1, 0.9] so that neither
crossover nor mutation is ever used with a probability below 0.1:

  * -ADAPT (NSGA-IIa, raw counts):    p_c = n_cx / (n_cx + n_mut)
  * -ADAPT-R (rate per produced child): p_c = r_cx / (r_cx + r_mut),
                                        r_cx = n_cx / used_cx, r_mut = n_mut / used_mut
Raw counts favour the operator that is currently used more often; the rate
removes that bias. If no offspring survives, p_c is kept. Start value
P_START = 0.5 (both operators equally likely, as in NSGA-IIa).

Crossover: sampled UCX-S / XCX-S (sigma = n/2) and exact XCX, i.e.
HYB-UCX-S-ADAPT(-R), HYB-XCX-S-ADAPT(-R), HYB-XCX-ADAPT(-R).
References in the same registry with the fixed p_crossover = 0.4 (identical to
ex20): HYB-UCX-S, HYB-XCX-S, HYB-XCX. All 40 instances, 10 repetitions, same
seeds as ex10/ex17/ex19-ex22. Every job additionally writes the CPU time
(cpu_time.csv) and, for the adaptive configurations, the p_c used in every
generation with the survivor counts that set the next one (pc_schedule.csv).
'''

REGISTRY_PATH = "results/approximations/ex25_adaptive_hybrid"
P_START, P_MIN = 0.5, 0.1
FIXED_PC = 0.4
# configuration -> (crossover in setup_crossover or None for exact XCX, credit of the adaptation or None for fixed p_c)
CONFIGS = {
    "HYB-UCX-S-ADAPT": ("UNION-S", "count"),
    "HYB-XCX-S-ADAPT": ("XOR-S", "count"),
    "HYB-XCX-ADAPT": (None, "count"),
    "HYB-UCX-S-ADAPT-R": ("UNION-S", "rate"),
    "HYB-XCX-S-ADAPT-R": ("XOR-S", "rate"),
    "HYB-XCX-ADAPT-R": (None, "rate"),
    "HYB-UCX-S": ("UNION-S", None),
    "HYB-XCX-S": ("XOR-S", None),
    "HYB-XCX": (None, None),
}
MU = 100
LAMBDAA = 100
GENS = 100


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

        crossover_name, credit = CONFIGS[config]
        adaptive = credit is not None
        crossover = (hybrid_setup.setup_crossover(graph, n) if crossover_name is None
                     else setup_crossover(graph, crossover_name, n))
        algorithm = NSGA2(
            mu=MU,
            lambdaa=LAMBDAA,
            initializer=setup_initializer(graph),
            crossover=crossover,
            mutator=hybrid_setup.setup_mutator(graph, n),
            p_crossover=P_START if adaptive else FIXED_PC,
            adaptive_p_crossover=adaptive,
            p_crossover_min=P_MIN,
            adaptive_credit=credit or "count",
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
        if adaptive:
            with open(os.path.join(out_path, "pc_schedule.csv"), "w") as f:
                f.write("gen,p_crossover,n_cx_survived,n_mut_survived,n_cx_used,n_mut_used\n")
                for g, (p, counts) in enumerate(
                        zip(algorithm.p_crossover_history, algorithm.contribution_history), start=1):
                    f.write(",".join(str(x) for x in (g, p) + counts) + "\n")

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
