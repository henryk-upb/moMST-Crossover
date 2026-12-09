#!/usr/bin/env python
import os
import random
import sys
import time

import pandas as pd

# expyrimenter is a git submodule under external/expyrimenter/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "expyrimenter"))
from Experiments.Backend import JoblibRunnerBackend

from Graph.Graph import Graph
from EA.Algorithms import NSGA2
from EA.Operators import UnionCrossoverSampled, IntersectionCrossoverSampled, XORCrossoverSampled
from EA.utils.EdgeOrderer import EdgeOrdererExact
from EA.utils.EdgeSampler import EdgeSamplerUniform
from EA.utils.RandomWeightSampler import RandomWeightSampler
from crossover_runner_expyrimenter import setup_initializer, objective_fun
from operator_comparison_runner_expyrimenter import setup_mutator as setup_mutator_by_name
from sampled_hybrids_runner_expyrimenter import build_registry
import pc_sweep_exact_xor_runner_expyrimenter as hybrid_setup

'''
SAMPLED CROSSOVER WITH SIGMA = n - 1 (ex33)

Like ex28 (sigma = 100, archive/runners/sampled_sigma100_runner_expyrimenter.py), but with
sigma = n - 1 = 99 and with USGS-PRE in the same registry as a runtime reference. The sigma = n/2
configurations are defined for validation, but not run (baselines: ex18 pure, ex20 hybrids):
  * UNION-S, INTER-S, XOR-S (sigma = n/2) and UNION-S99, INTER-S99, XOR-S99 (sigma = n - 1): pure
  * HYB-UCX-S, HYB-XCX-S and HYB-UCX-S99, HYB-XCX-S99: + USGS-PRE, either/or, p_crossover = 0.4
  * USGS-PRE: pure mutation
Same seed rule as ex10/ex18/ex20, so the sigma = n/2 configurations and USGS-PRE reproduce ex18/ex20.
'''

REGISTRY_PATH = "results/approximations/ex33_sampled_sigma_n1"
CX = {"UCX": UnionCrossoverSampled, "ICX": IntersectionCrossoverSampled, "XCX": XORCrossoverSampled}
PURE_NAMES = {"UCX": "UNION", "ICX": "INTER", "XCX": "XOR"}
# config -> (crossover class, sigma rule, hybrid?)
SETUPS = {}
for key, cls in CX.items():
    SETUPS[f"{PURE_NAMES[key]}-S"] = (cls, "half", False)
    SETUPS[f"{PURE_NAMES[key]}-S99"] = (cls, "n1", False)
for key in ("UCX", "XCX"):
    SETUPS[f"HYB-{key}-S"] = (CX[key], "half", True)
    SETUPS[f"HYB-{key}-S99"] = (CX[key], "n1", True)
# the sigma = n/2 configurations are not run again: their results are in ex18 (pure) and ex20 (hybrids)
CONFIGS = [c for c in SETUPS if c.endswith("S99")] + ["USGS-PRE"]
HYBRID_PC = 0.4
MU = 100
LAMBDAA = 100
GENS = 100


def make_crossover(graph, cls, sigma):
    # identical construction to crossover_runner_expyrimenter.setup_crossover, only sigma differs
    obj = cls(graph, EdgeSamplerUniform(graph.get_edges()), EdgeOrdererExact(), RandomWeightSampler(), sigma=sigma)
    return lambda x, y: obj.create(x, y)


def make_runner(registry_path):
    def run_experiment(jobid, params):
        config = params["config"]
        repl = int(params["repl"])

        # common random numbers: same seed rule as ex10/ex18/ex20
        random.seed(repl)
        seed = random.randint(1, 1_000_000)
        random.seed(seed)

        graph = Graph.import_grapherator_format(params["instance"])
        n = graph.get_n()

        if config == "USGS-PRE":
            algo_kwargs = dict(crossover=None, mutator=setup_mutator_by_name(graph, "USGS-PRE", n))
        else:
            cls, rule, hybrid = SETUPS[config]
            sigma = n // 2 if rule == "half" else n - 1
            algo_kwargs = dict(crossover=make_crossover(graph, cls, sigma), mutator=None)
            if hybrid:
                algo_kwargs.update(mutator=hybrid_setup.setup_mutator(graph, n), p_crossover=HYBRID_PC)

        algorithm = NSGA2(mu=MU, lambdaa=LAMBDAA, initializer=setup_initializer(graph),
                          objective_fun=objective_fun, max_evals=MU + LAMBDAA * GENS, log_every=10,
                          **algo_kwargs)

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
        return {"runtime": total_time, "cpu_time": cpu_time}

    return run_experiment


if __name__ == "__main__":
    path_to_instances = "instances/100"
    instances = sorted((os.path.join(path_to_instances, f) for f in os.listdir(path_to_instances)),
                       key=lambda p: (int(p.rsplit("_", 1)[1].split(".")[0]), p))
    repls = list(range(1, 11))

    reg = build_registry(REGISTRY_PATH, instances, CONFIGS, repls,
                         backend=JoblibRunnerBackend(ncores=os.cpu_count() - 1))
    print(reg)
    reg.run(make_runner(REGISTRY_PATH), batchsize=3 * (os.cpu_count() - 1))

    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())
    res = reg.get_results(jobids=reg.get_done(), simplify=True)
    print(pd.DataFrame(res).to_string())
