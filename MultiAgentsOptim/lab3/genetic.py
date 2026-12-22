"""Позиционный ГА: турнир, одноточечное скрещивание, мутация, элитизм и память."""

import math
import random

import numpy as np

from common.problem import random_solution, repair


def genetic(problem, start, meter, seed, population=60, mutation=0.05,
            crossover=0.9, elitism=0.05, memory=0, callback=None, period=100):
    rng = random.Random(seed)
    population = max(2, int(population))
    # Порядок генов фиксирован. Соседние позиции сгруппированы по нужным комнатам.
    order = sorted(range(problem["n"]), key=lambda i: (problem["owners"][i]["rooms"],
                                                     -problem["weights"][i], i))
    people, values = [], []
    for i in range(min(population, meter.limit - meter.used)):
        x = list(start) if i == 0 else random_solution(problem, rng)
        people.append(x)
        values.append(meter.evaluate(x))
    archive = []
    history = []
    generation = 0

    while people:
        ranking = sorted(range(len(people)), key=lambda i: values[i], reverse=True)
        history.append({
            "generation": generation, "evaluations": meter.used,
            "best": max(values), "mean": float(np.mean(values)),
            "variance": float(np.var(np.asarray(people), axis=0).mean()),
            "unique_share": len({tuple(x) for x in people}) / len(people),
            "feasible": sum(v > -problem["violation_penalty"] / 2 for v in values),
        })
        if meter.used >= meter.limit:
            break

        if memory:
            pool = archive + [(values[i], people[i].copy()) for i in ranking[:memory]]
            pool.sort(key=lambda item: item[0], reverse=True)
            archive, seen = [], set()
            for value, x in pool:
                if tuple(x) not in seen:
                    archive.append((value, x))
                    seen.add(tuple(x))
                if len(archive) == memory:
                    break

        elite_count = min(len(people) - 1, math.ceil(population * elitism))
        children = [people[i].copy() for i in ranking[:elite_count]]
        child_values = [values[i] for i in ranking[:elite_count]]
        while len(children) < population and meter.used < meter.limit:
            parents = []
            for _ in range(2):
                candidates = rng.sample(range(len(people)), min(3, len(people)))
                parents.append(people[max(candidates, key=lambda i: values[i])])
            child = parents[0].copy()
            if rng.random() < crossover and len(order) > 1:
                cut = rng.randrange(1, len(order))
                for owner in order[cut:]:
                    child[owner] = parents[1][owner]
            for owner in order:
                if rng.random() < mutation:
                    child[owner] = rng.choice(problem["choices"][owner] or [-1])
            child = repair(problem, child, rng)
            children.append(child)
            child_values.append(meter.evaluate(child))

        # Память хранит исторические решения, а элитизм — только текущих родителей.
        for value, x in archive:
            worst = min(range(len(children)), key=lambda i: child_values[i])
            if value > child_values[worst]:
                children[worst], child_values[worst] = x.copy(), value
        people, values = children, child_values
        generation += 1
        if callback and generation % period == 0 and meter.used < meter.limit:
            x, value = callback(meter.best, meter, rng)
            worst = min(range(len(people)), key=lambda i: values[i])
            people[worst], values[worst] = list(x), value

    result = meter.result()
    result["population_history"] = history
    result["parameters"] = dict(population=population, mutation=mutation,
                                crossover=crossover, elitism=elitism, memory=memory)
    return result
