"""Параметры tabu и отжига, одинаковые бюджеты и начальные решения."""

import time

from common.output import add_result
from common.problem import Budget, fitness
from lab1.greedy import run_greedy
from lab2.search import anneal, tabu


def run(problem, cfg, bundle):
    seeds = range(cfg["seed"], cfg["seed"] + cfg["runs"])
    starts = {}
    for seed in seeds:
        started = time.perf_counter()
        starts[seed] = run_greedy(problem, seed)[0]
        value = fitness(problem, starts[seed])
        add_result(bundle, "greedy", seed, {"solution": starts[seed], "score": value,
                   "evaluations": 1, "history": [[1, value]]}, time.perf_counter() - started, problem)

    cases = [("tabu", k, asp) for k in cfg["tenures"] for asp in cfg["aspiration"]]
    cases += [("anneal", temp, alpha) for temp in cfg["temperatures"] for alpha in cfg["cooling"]]
    for name, first, second in cases:
        label = f"tabu_k{first}_asp{int(second)}" if name == "tabu" else f"sa_T{first}_a{second}"
        for seed in seeds:
            meter = Budget(problem, cfg["budget"])
            started = time.perf_counter()
            if name == "tabu":
                result = tabu(problem, starts[seed], meter, seed, first, second, cfg["trials"])
            else:
                result = anneal(problem, starts[seed], meter, seed, first, second, cfg["trials"])
            add_result(bundle, label, seed, result, time.perf_counter() - started, problem)
        print(f"ЛР2: {label}, {cfg['runs']} прогонов готовы")
