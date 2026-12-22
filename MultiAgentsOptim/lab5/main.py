"""Без уточнения, уточнение в конце и каждые 100 шагов/поколений."""

import random
import time

from common.output import add_result
from common.problem import Budget
from lab2.search import anneal
from lab3.genetic import genetic
from lab5.local import local_search


def run(problem, cfg, bundle, sources):
    for source_name, start in sources.items():
        cases = [("none", "none")]
        cases += [(method, schedule) for method in ("best", "first", "random")
                  for schedule in ("end", "periodic")]
        for method, schedule in cases:
            label = f"{source_name}_{method}_{schedule}"
            for seed in range(cfg["seed"], cfg["seed"] + cfg["runs"]):
                total = cfg["budget"]
                reserved = min(cfg["local_budget"], max(1, total // 4)) if schedule == "end" else 0
                meter = Budget(problem, total - reserved)
                local_time, local_calls, local_gain = 0.0, 0, 0.0

                def refine(x, current_meter, rng):
                    nonlocal local_time, local_calls, local_gain
                    previous = current_meter.best_score
                    before = current_meter.used
                    began = time.perf_counter()
                    answer = local_search(problem, x, current_meter, rng, method, cfg["local_budget"])
                    local_time += time.perf_counter() - began
                    local_calls += current_meter.used - before
                    local_gain += current_meter.best_score - previous
                    return answer

                callback = refine if schedule == "periodic" else None
                started = time.perf_counter()
                if source_name == "lab2":
                    anneal(problem, start, meter, seed, callback=callback, period=cfg["period"])
                else:
                    genetic(problem, start, meter, seed, population=30, memory=3,
                            callback=callback, period=cfg["period"])
                if schedule == "end":
                    meter.limit = total
                    refine(meter.best, meter, random.Random(seed))
                result = meter.result()
                result["local_gain"] = local_gain
                result["local_seconds"], result["local_evaluations"] = local_time, local_calls
                add_result(bundle, label, seed, result, time.perf_counter() - started, problem)
            print(f"ЛР5: {label}, {cfg['runs']} прогонов готовы")
    bundle["notes"] = ["Стартовые решения — лучшие допустимые из ЛР2 и ЛР3 того же режима и файла данных.",
                       "Все схемы имеют один верхний бюджет. Полный/первый спуск могут остановиться раньше.",
                       f"Промежуточный поиск вызывается каждые {cfg['period']} итераций отжига или поколений ГА.",
                       "Никакого обещанного улучшения нет: если старт уже на плато, уточнение может ничего не добавить."]
