"""Сравниваем UCB и все пять одиночных эвристик на одинаковом бюджете."""

import time

from common.output import add_result
from lab1.greedy import run_greedy
from lab6.hyper import METHODS, apply_method, ucb


def run(problem, cfg, bundle):
    for seed in range(cfg["seed"], cfg["seed"] + cfg["runs"]):
        start = run_greedy(problem, seed)[0]
        for name in METHODS + ["ucb"]:
            started = time.perf_counter()
            if name == "ucb":
                result = ucb(problem, start, seed, cfg["budget"], cfg["block"])
            else:
                result = apply_method(problem, start, name, seed, cfg["budget"])
            add_result(bundle, name, seed, result, time.perf_counter() - started, problem)
        print(f"ЛР6: seed {seed}, готово")
    bundle["notes"] = ["Бюджет UCB — 1 начальная оценка плюс сумма allocation.evaluations = полный бюджет.",
                       "Награда UCB — прирост F за вызов. Для отбора используется средняя награда, не её сумма.",
                       "Состояние tabu/популяция перезапускаются в блоках от общего лучшего решения.",
                       "Портфель не обязан выигрывать у лучшего одиночного метода."]
