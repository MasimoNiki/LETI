"""Тестовые функции и отдельная настройка жадного квартирного решателя."""

import time

import numpy as np

from common.output import add_result
from common.problem import fitness
from lab1.greedy import run_greedy
from lab4.swarm import Swarm, rastrigin, rosenbrock, sphere
from lab4.tuning import parameter_greedy


def run(problem, cfg, bundle):
    functions = [("sphere", sphere, -5.12, 5.12), ("rastrigin", rastrigin, -5.12, 5.12),
                 ("rosenbrock", rosenbrock, -5, 10)]
    for name, function, low, high in functions:
        task = {"dim": 10, "lb": low, "ub": high, "f": function}
        for method in ("pso", "aco", "gwo", "gsa"):
            for seed in range(cfg["seed"], cfg["seed"] + cfg["runs"]):
                swarm = Swarm(task, method, cfg["population"], cfg["iterations"], seed)
                started = time.perf_counter()
                x, value, history = swarm.run()
                bundle["runs"].append({"name": method, "seed": seed, "problem": name,
                                       "score": value, "seconds": time.perf_counter() - started,
                                       "evaluations": swarm.evaluations, "history": history,
                                       "best_point": x.tolist()})
            print(f"ЛР4: {name}, {method}, {cfg['runs']} прогонов готовы")

    def tuning_cost(points):
        # Внешняя F фиксирована. Нельзя улучшить результат одним уменьшением штрафа theta.
        return np.array([-fitness(problem, parameter_greedy(problem, theta)) for theta in points])

    task = {"dim": 3, "lb": [0, 0, 0.1], "ub": [2, 10, 3], "f": tuning_cost,
            "initial": [0.001, 10, 1]}
    for seed in range(cfg["seed"], cfg["seed"] + cfg["tuning_runs"]):
        started = time.perf_counter()
        swarm = Swarm(task, "pso", cfg["tuning_population"], cfg["tuning_iterations"], seed)
        theta, cost, history = swarm.run()
        x = parameter_greedy(problem, theta)
        result = {"solution": x, "score": -cost, "evaluations": swarm.evaluations,
                  "history": [[n, -value] for n, value in history], "theta": theta.tolist()}
        add_result(bundle, "pso_tuning", seed, result, time.perf_counter() - started, problem)

        started = time.perf_counter()
        x = run_greedy(problem, seed)[0]
        score = fitness(problem, x)
        add_result(bundle, "greedy", seed, {"solution": x, "score": score,
                   "evaluations": 1, "history": [[1, score]]}, time.perf_counter() - started, problem)

    bundle["notes"] = ["ACO использует 50 уровней, поэтому точный ноль Sphere и Rastrigin отсутствует на сетке.",
                       "Настройка theta минимизирует -F при фиксированной внешней оценке; неверные назначения штрафуются.",
                       "lambda в surrogate считается на 100 м²; это масштабирование координаты theta, а не смена внешней F."]
