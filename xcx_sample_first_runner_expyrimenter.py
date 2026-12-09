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
from EA.Operators import XORCrossoverSampled, XORCrossoverSampledSampleFirst
from EA.utils.EdgeOrderer import EdgeOrdererExact
from EA.utils.EdgeSampler import EdgeSamplerUniform
from EA.utils.RandomWeightSampler import RandomWeightSampler
from crossover_runner_expyrimenter import setup_initializer, objective_fun
from operator_comparison_runner_expyrimenter import setup_mutator as setup_mutator_by_name
from sampled_hybrids_runner_expyrimenter import build_registry
import pc_sweep_exact_xor_runner_expyrimenter as hybrid_setup

'''
XCX-S WITH THE SAMPLED EDGES INJECTED BEFORE THE FALLBACK (ex34)

XOR-S adds the intersection I to the candidates whenever the symmetric difference R alone does
not connect all nodes. XOR-SF (EA.Operators.XORCrossoverSampledSampleFirst) tests R u S instead,
so I is only added if R and the sampled edges together still cannot connect all nodes.
sigma = n/2 as in the thesis, same random numbers and seed rule as ex18/ex20:
  * XOR-SF:     pure
  * HYB-XCX-SF: XOR-SF + USGS-PRE, either/or, p_crossover = 0.4
  * USGS-PRE:   runtime reference in the same registry
Baselines: ex18 (XOR-S), ex20 (HYB-XCX-S). XOR-S / HYB-XCX-S are defined for validation, not run.

With --sigma-n1 (ex35): the same with sigma = n - 1 = 99 (XOR-SF99, HYB-XCX-SF99, USGS-PRE),
registry results/approximations/ex35_xcx_sample_first_sigma_n1; baselines from ex33 (XOR-S99, HYB-XCX-S99).
Per job, fallback.csv stores the number of crossover calls, the calls in which (V, R) is not
connected (fallback of XOR-S) and those in which (V, R u S) is not connected (fallback of XOR-SF).
'''

REGISTRY_PATH = "results/approximations/ex34_xcx_sample_first"
SETUPS = {"XOR-S": (XORCrossoverSampled, False), "HYB-XCX-S": (XORCrossoverSampled, True),
          "XOR-SF": (XORCrossoverSampledSampleFirst, False), "HYB-XCX-SF": (XORCrossoverSampledSampleFirst, True)}
CONFIGS = ["XOR-SF", "HYB-XCX-SF", "USGS-PRE"]
SIGMA_N1 = "--sigma-n1" in sys.argv
if SIGMA_N1:
    REGISTRY_PATH = "results/approximations/ex35_xcx_sample_first_sigma_n1"
    SETUPS.update({k + "99": v for k, v in SETUPS.items()})
    CONFIGS = ["XOR-SF99", "HYB-XCX-SF99", "USGS-PRE"]
HYBRID_PC = 0.4
MU = 100
LAMBDAA = 100
GENS = 100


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

        cx = None
        if config == "USGS-PRE":
            algo_kwargs = dict(crossover=None, mutator=setup_mutator_by_name(graph, "USGS-PRE", n))
        else:
            cls, hybrid = SETUPS[config]
            # identical construction to crossover_runner_expyrimenter.setup_crossover
            cx = cls(graph, EdgeSamplerUniform(graph.get_edges()), EdgeOrdererExact(), RandomWeightSampler(),
                     sigma=n - 1 if config.endswith("99") else n // 2)
            algo_kwargs = dict(crossover=lambda x, y: cx.create(x, y), mutator=None)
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
        result = {"runtime": total_time, "cpu_time": cpu_time}
        if hasattr(cx, "n_fallback"):
            with open(os.path.join(out_path, "fallback.csv"), "w") as f:
                f.write(f"n_calls,n_fallback_r,n_fallback\n{cx.n_calls},{cx.n_fallback_r},{cx.n_fallback}\n")
            result.update(n_calls=cx.n_calls, n_fallback_r=cx.n_fallback_r, n_fallback=cx.n_fallback)
        return result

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
