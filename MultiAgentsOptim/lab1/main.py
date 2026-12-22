"""ЛР1: четыре способа распределения одного набора квартир."""

import time

from common.output import add_result
from common.problem import fitness
from lab1.auctions import run_auction
from lab1.greedy import run_greedy


def run(problem, cfg, bundle):
    for seed in range(cfg["seed"], cfg["seed"] + cfg["runs"]):
        for name in ("greedy", "english", "first_price", "vickrey"):
            started = time.perf_counter()
            if name == "greedy":
                answer, trace, stats = run_greedy(problem, seed)
            else:
                answer, trace, stats = run_auction(problem, seed, cfg, name,
                                                  cfg["details"] and seed == cfg["seed"])
            value = fitness(problem, answer)
            result = {"solution": answer, "score": value, "evaluations": 1,
                      "history": [[1, value]], "stats": stats}
            if trace:
                result["auction_log"] = trace
            add_result(bundle, name, seed, result, time.perf_counter() - started, problem)
        print(f"ЛР1: seed {seed}, готово")
