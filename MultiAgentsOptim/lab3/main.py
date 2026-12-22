"""Отдельные серии: размер популяции, операторы, элитизм, память."""

import time

from common.output import add_result
from common.problem import Budget
from lab1.greedy import run_greedy
from lab3.genetic import genetic


def run(problem, cfg, bundle):
    baseline = dict(population=60, mutation=0.05, crossover=0.9, elitism=0.05, memory=0)
    cases = []
    for population in cfg["populations"]:
        cases.append((f"pop{population}", {**baseline, "population": population}))
    for mutation in cfg["mutations"]:
        for crossover in cfg["crossovers"]:
            cases.append((f"mut{mutation}_cross{crossover}", {**baseline, "mutation": mutation, "crossover": crossover}))
    for elitism in cfg["elitism"]:
        cases.append((f"elite{elitism}", {**baseline, "elitism": elitism}))
    for memory in cfg["memory"]:
        cases.append((f"memory{memory}", {**baseline, "memory": memory}))
    for label, params in cases:
        for seed in range(cfg["seed"], cfg["seed"] + cfg["runs"]):
            start = run_greedy(problem, seed)[0]
            meter = Budget(problem, cfg["budget"])
            started = time.perf_counter()
            result = genetic(problem, start, meter, seed, **params)
            add_result(bundle, label, seed, result, time.perf_counter() - started, problem)
        print(f"ЛР3: {label}, {cfg['runs']} прогонов готовы")
