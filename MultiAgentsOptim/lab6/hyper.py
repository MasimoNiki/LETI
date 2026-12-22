"""UCB выбирает, какой из пяти эвристик дать следующий небольшой бюджет."""

import math
import random

import numpy as np

from common.problem import Budget, repair
from lab2.search import anneal, tabu
from lab3.genetic import genetic
from lab5.local import local_search


METHODS = ["greedy", "tabu", "anneal", "genetic", "local"]


def apply_method(problem, start, name, seed, limit):
    meter = Budget(problem, limit)
    rng = random.Random(seed)
    if name == "tabu":
        return tabu(problem, start, meter, seed)
    if name == "anneal":
        return anneal(problem, start, meter, seed)
    if name == "genetic":
        return genetic(problem, start, meter, seed, population=10, memory=3)
    if name == "local":
        local_search(problem, start, meter, rng, "random")
        return meter.result()
    if name != "greedy":
        raise ValueError(name)
    meter.evaluate(start)
    while meter.used < meter.limit:
        # Частично освобождаем квартиры и жадно достраиваем; это отдельный источник кандидатов.
        x = meter.best.copy()
        for i in rng.sample(range(problem["n"]), max(1, problem["n"] // 5)):
            x[i] = -1
        meter.evaluate(repair(problem, x, rng))
    return meter.result()


def ucb(problem, start, seed, limit=20000, block=50):
    meter = Budget(problem, limit)
    meter.evaluate(start)
    rng = random.Random(seed)
    pulls = [0] * len(METHODS)
    rewards = [0.0] * len(METHODS)
    spent = [0] * len(METHODS)
    choices = []
    improvements = [0] * len(METHODS)

    while meter.used < limit:
        if 0 in pulls:
            index = pulls.index(0)
        else:
            total = sum(pulls)
            scores = [rewards[i] / pulls[i] + math.sqrt(2 * math.log(total) / pulls[i])
                      for i in range(len(METHODS))]
            index = int(np.argmax(scores))
        before = meter.best_score
        result = apply_method(problem, meter.best, METHODS[index], rng.randrange(2**31),
                              min(block, limit - meter.used))
        gain = max(0.0, result["score"] - before)
        meter.used += result["evaluations"]
        if result["score"] > meter.best_score:
            meter.best, meter.best_score = result["solution"], result["score"]
        meter.history.append([meter.used, meter.best_score])
        pulls[index] += 1
        spent[index] += result["evaluations"]
        rewards[index] += gain
        improvements[index] += result["improvements"]
        choices.append([meter.used, index, gain, result["evaluations"], result["improvements"]])

    result = meter.result()
    result["choices"] = choices
    result["improvements"] = sum(improvements)
    result["allocation"] = [{"method": METHODS[i], "evaluations": spent[i],
                             "calls": pulls[i], "gain": rewards[i], "improvements": improvements[i]} for i in range(len(METHODS))]
    result["initial_evaluations"] = 1
    return result
