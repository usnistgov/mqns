"""
This script evaluates multiplexing schemes serving concurrent requests over a shared link.

.. figure:: /_static/examples/multi_request_single_path.png
   :alt: topology diagram
   :align: center

The topology models two distinct paths, S1-D1 and S2-D2, which has a shared link R2-R3.
The script evaluates and benchmarks three multiplexing schemes:

* Statistical Multiplexing
* Dynamic EPR Allocation with random allocation
* Dynamic EPR Allocation with swap-weighted allocation

Simulations run under a proactive centralized configuration across varying memory coherence times
(5 ms, 10 ms, and 20 ms). The script tracks the impacts of traffic contention and capacity sharing
on end-to-end throughput and average state fidelity for both paths, outputting comparative plots
and JSON data summaries.
"""

import itertools
import json
from multiprocessing import Pool, freeze_support
from typing import NamedTuple, cast

import numpy as np
from tap import Tap

from mqns.network.builder import CTRL_DELAY, NetworkBuilder
from mqns.network.consumer import RequestCounters
from mqns.network.proactive import MuxSchemeDynamicEpr, MuxSchemeInput, MuxSchemeStatistical
from mqns.simulator import Simulator
from mqns.utils import log, rng, seed_seq_env

from examples_common.plotting import Axes2D, mpl, plt, plt_save

log.set_default_level("CRITICAL")


class Args(Tap):
    workers: int = 1  # number of workers for parallel execution
    runs: int = 10  # number of trials per parameter set
    sim_duration: float = 3  # simulation duration in seconds
    json: str = ""  # save results as JSON file
    plt: str = ""  # save plot as image file


PATH_TITLES = ("S1-D1", "S2-D2")
N_PATHS = len(PATH_TITLES)


def run_simulation(seed: int, args: Args, mux: MuxSchemeInput, t_cohere: float):
    rng.reseed(seed)

    net = (
        NetworkBuilder()
        .topo(
            channels=[
                ("S1-R1", 10),
                ("R1-R2", 10),
                ("R2-R3", 10),
                ("R3-D1", 10),
                ("S2-R4", 10),
                ("R4-R2", 15),
                ("R3-D2", 15),
            ],
            t_cohere=t_cohere,
        )
        .proactive_centralized(mux=mux)
        .request("S1-D1", req_id=1)
        .request("S2-D2", req_id=2)
        .make_network()
    )

    s = Simulator(0, args.sim_duration + CTRL_DELAY, accuracy=1000000, install_to=(log, net))
    s.run()

    #### get stats: e2e_rate and mean_fidelity
    # [(path 1), (path 2), ...]
    consume_cnts = [
        RequestCounters.of(net, 1, "S1-D1"),
        RequestCounters.of(net, 2, "S2-D2"),
    ]
    return [(c.get_rate(args.sim_duration), c.consumed_avg_fidelity) for c in consume_cnts]


class PathStats(NamedTuple):
    rate_mean: float
    rate_std: float
    fid_mean: float
    fid_std: float


def run_row(args: Args, strategy: str, t_cohere: float) -> list[PathStats]:
    mux = STRATEGIES[strategy]

    path_rates: list[list[float]] = [[] for _ in range(N_PATHS)]
    path_fids: list[list[float]] = [[] for _ in range(N_PATHS)]

    for seed in seed_seq_env(args.runs, 100):
        print(f"{strategy}, T_cohere={t_cohere:.3f}, seed={seed}")
        res = run_simulation(seed, args, mux, t_cohere)
        for path, (rate, fid) in enumerate(res):
            path_rates[path].append(rate)
            path_fids[path].append(fid)

    return [
        PathStats(np.mean(rates).item(), np.std(rates).item(), np.mean(fids).item(), np.std(fids).item())
        for rates, fids in zip(path_rates, path_fids, strict=True)
    ]


def plot(results: dict[str, list[list[PathStats]]], *, save_plt: str):
    mpl.rcParams.update(
        {
            "font.size": 18,
            "axes.titlesize": 18,
            "axes.labelsize": 18,
            "legend.fontsize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "figure.titlesize": 22,
            "lines.linewidth": 2,
            "lines.markersize": 7,
            "errorbar.capsize": 4,
        }
    )

    fig, axs = plt.subplots(nrows=2, ncols=N_PATHS, figsize=(9, 8), sharex=True, sharey="row")
    axs = cast(Axes2D, axs)

    for strategy in STRATEGIES:
        for (path, path_title), res_sp in zip(enumerate(PATH_TITLES), results[strategy], strict=True):
            # Plot Entanglement Rate
            ax = axs[0, path]
            ax.errorbar(
                [t * 1e3 for t in T_COHERE_VALUES],
                [r.rate_mean for r in res_sp],
                yerr=[r.rate_std for r in res_sp],
                marker="o",
                label=strategy,
            )
            ax.set_title(path_title)
            ax.set_ylabel("E2E Rate (eps)")
            ax.grid(True)

            # Plot Fidelity
            ax = axs[1, path]
            ax.errorbar(
                [t * 1e3 for t in T_COHERE_VALUES],
                [r.fid_mean for r in res_sp],
                yerr=[r.fid_std for r in res_sp],
                marker="s",
                label=strategy,
            )
            ax.set_title(path_title)
            ax.set_xlabel("T_cohere (ms)")
            ax.set_ylabel("Fidelity")
            ax.grid(True)

    axs[1, -1].legend(title="Strategy", loc="lower right")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    plt_save(save_plt)


# Simulation constants
STRATEGIES: dict[str, MuxSchemeInput] = {
    "Statistical Mux.": MuxSchemeStatistical(coordinated_decisions=False),
    "Random Alloc.": MuxSchemeDynamicEpr(),
    "Swap-weighted Alloc.": MuxSchemeDynamicEpr(select_path="swap_weighted"),
}
T_COHERE_VALUES = [5e-3, 10e-3, 20e-3]

if __name__ == "__main__":
    freeze_support()
    args = Args().parse_args()

    with Pool(processes=args.workers) as pool:
        rows = pool.starmap(run_row, itertools.product([args], STRATEGIES, T_COHERE_VALUES))

    results: dict[str, list[list[PathStats]]] = {
        strategy: [[] for _ in PATH_TITLES] for strategy in STRATEGIES
    }  # strategy->path->t_cohere_index
    for (strategy, t_cohere), row in zip(itertools.product(STRATEGIES, T_COHERE_VALUES), rows, strict=True):
        _ = t_cohere
        for path, stats in enumerate(row):
            results[strategy][path].append(stats)

    if args.json:
        with open(args.json, "w") as file:
            json.dump(results, file)

    plot(results, save_plt=args.plt)
